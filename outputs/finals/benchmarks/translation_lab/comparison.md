# Both tracks · detailed experiment log

Higher scores are better. A dash means there was no matching checkpoint or evaluation. Each mean weights its folds equally. The replay uses the former semifinal test labels now available for evaluation, with models trained on the former training split. It overlaps with the random folds and is reported separately.

## Track 1 · translation

All five folds use the same shuffled splits as the previous study. Each fold fits its tokenizer, sentence library and language targets on its own training examples. The translation encoders can transfer weights from recognition because the track IDs are disjoint.

| Model | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Mean 0–4 | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MixedDecoder | 0.16037 | 0.15453 | 0.15745 | 0.14447 | 0.17842 | 0.16173 | 0.16154 | 0.15990 | 0.12528 |
| DecoderRank | 0.15931 | 0.15260 | 0.15595 | 0.15527 | 0.17977 | 0.16516 | 0.16673 | 0.16242 | 0.12938 |
| ConfidenceGate | 0.15944 | 0.14918 | 0.15431 | 0.15655 | 0.17888 | 0.16509 | 0.16684 | 0.16183 | 0.12927 |
| Mixed | 0.15456 | 0.15392 | 0.15424 | 0.14358 | 0.17644 | 0.16546 | 0.16183 | 0.15879 | 0.12393 |
| Agreement | 0.15554 | 0.15183 | 0.15368 | 0.14645 | 0.17156 | 0.15488 | 0.15763 | 0.15605 | 0.13066 |
| RelativeDecoder | 0.15655 | 0.14739 | 0.15197 | 0.14022 | 0.16410 | 0.15848 | 0.15427 | 0.15335 | 0.11698 |
| Relative | 0.14904 | 0.15185 | 0.15045 | 0.14052 | 0.16643 | 0.15985 | 0.15560 | 0.15354 | 0.12375 |
| SegmentOverlap | 0.15571 | 0.14111 | 0.14841 | 0.13012 | 0.16618 | 0.15237 | 0.14956 | 0.14910 | 0.13061 |
| RankFusion | 0.15579 | 0.14036 | 0.14808 | 0.14509 | 0.17864 | 0.16677 | 0.16350 | 0.15733 | 0.13632 |
| AnatomyOverlap | 0.14959 | 0.13242 | 0.14101 | 0.13383 | 0.18163 | 0.14862 | 0.15469 | 0.14922 | 0.12232 |
| SegmentTFIDF | 0.15057 | 0.12578 | 0.13818 | 0.13860 | 0.16178 | 0.15007 | 0.15015 | 0.14536 | 0.10965 |
| Phrase retrieval | 0.15184 | 0.12314 | 0.13749 | 0.13079 | 0.15878 | 0.14668 | 0.14542 | 0.14225 | 0.10606 |
| DecoderOnlyRank | 0.11733 | 0.12113 | 0.11923 | 0.11244 | 0.10890 | 0.14214 | 0.12116 | 0.12039 | 0.09491 |
| gru_base s42 | 0.08997 | 0.11715 | 0.10356 | 0.08211 | 0.09160 | 0.11489 | 0.09620 | 0.09915 | 0.07373 |
| attention_concepts s42 | 0.08263 | 0.11523 | 0.09893 | 0.06232 | 0.08117 | 0.11989 | 0.08779 | 0.09225 | 0.08011 |
| gru_transfer s42 | 0.09389 | 0.10340 | 0.09864 | 0.09627 | 0.09140 | 0.10816 | 0.09861 | 0.09862 | 0.07798 |
| gru_bpe s42 | 0.07894 | 0.11297 | 0.09595 | 0.07355 | 0.08657 | 0.09562 | 0.08525 | 0.08953 | 0.08048 |
| tcn_concepts s42 | 0.07963 | 0.10774 | 0.09368 | 0.09660 | 0.08973 | 0.11937 | 0.10190 | 0.09861 | 0.08892 |
| gru_lexicon s42 | 0.08539 | 0.09757 | 0.09148 | 0.07716 | 0.08051 | 0.10561 | 0.08776 | 0.08925 | 0.06793 |
| gru_concepts s42 | 0.08384 | 0.09492 | 0.08938 | 0.08078 | 0.09903 | 0.11311 | 0.09764 | 0.09434 | 0.08345 |

## Translation with sentence signers held out

Each of the four largest signers is held out in turn. The two single-clip signers share a group. The last column scores all 281 predictions together. This split excludes the held-out signers from sentence training only. Recognition pretraining can still include those signers.

| Method | 193 clips | 40 clips | 24 clips | 22 clips | 2 clips | Pooled |
|---|---:|---:|---:|---:|---:|---:|
| Phrase retrieval | 0.03999 | 0.07538 | 0.03113 | 0.03235 | 0.19931 | 0.04481 |
| gru_base s42 | 0.04547 | 0.03598 | 0.03147 | 0.02780 | 0.19430 | 0.04260 |
| gru_concepts s42 | 0.04568 | 0.03292 | 0.02714 | 0.04304 | 0.02097 | — |
| tcn_concepts s42 | 0.04172 | 0.04060 | 0.03183 | 0.03128 | 0.16369 | — |
| SegmentTFIDF | 0.04126 | 0.07957 | 0.03201 | 0.06400 | 0.24676 | 0.04916 |
| SegmentOverlap | 0.04120 | 0.05673 | 0.02886 | 0.04219 | 0.24676 | 0.04390 |
| AnatomyOverlap | 0.04090 | 0.05455 | 0.02005 | 0.02124 | 0.27126 | 0.04116 |
| RankFusion | 0.04035 | 0.07693 | 0.03285 | 0.03397 | 0.24676 | 0.04588 |
| DecoderRank | 0.04158 | 0.06784 | 0.03021 | 0.03794 | 0.24676 | 0.04552 |
| Relative | 0.03908 | 0.05675 | 0.03846 | 0.05295 | 0.24676 | 0.04411 |
| RelativeDecoder | 0.04204 | 0.05637 | 0.03860 | 0.06793 | 0.24676 | 0.04727 |
| Mixed | 0.04043 | 0.06183 | 0.02507 | 0.06215 | 0.24676 | 0.04533 |
| MixedDecoder | 0.04176 | 0.06457 | 0.02498 | 0.07238 | 0.24676 | 0.04743 |
| Agreement | 0.04300 | 0.06636 | 0.03984 | 0.06174 | 0.24676 | 0.04898 |

## Track 2 · recognition

Recognition keeps every one-example class in training, so the validation scores describe repeated signs. The verifiers score hand shape and motion. Dual adds BiLSTM. TCN refers to the prior dilated temporal CNN with seed 2026. Only folds 0 and 1 and the replay have matching BiLSTM weights. Models without BiLSTM can be compared across all five folds.

| Model | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Mean 0–4 | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| regional s42 + TCN + dual | 0.23914 | 0.28836 | 0.26375 | — | — | — | — | — | 0.17460 |
| regional s137 + TCN + dual | 0.22731 | 0.28932 | 0.25831 | — | — | — | — | — | 0.16627 |
| regional_class s137 + TCN + dual | 0.23758 | 0.27675 | 0.25716 | — | — | — | — | — | 0.17337 |
| regional s2026 + TCN + dual | 0.21762 | 0.29172 | 0.25467 | — | — | — | — | — | 0.18156 |
| TCN 2026 + dual | 0.23668 | 0.26911 | 0.25289 | — | — | — | — | — | 0.17064 |
| pyramid s2026 + dual | 0.22465 | 0.27403 | 0.24934 | — | — | — | — | — | 0.18067 |
| regional_class s42 + TCN + dual | 0.23849 | 0.25854 | 0.24851 | — | — | — | — | — | 0.17993 |
| regional s137 + dual | 0.22784 | 0.26594 | 0.24689 | — | — | — | — | — | 0.16031 |
| regional_class s2026 + TCN + dual | 0.21681 | 0.27019 | 0.24350 | — | — | — | — | — | 0.18782 |
| regional_class s42 + dual | 0.22384 | 0.25552 | 0.23968 | — | — | — | — | — | 0.17548 |
| regional_class s137 + dual | 0.21917 | 0.25683 | 0.23800 | — | — | — | — | — | 0.14840 |
| pyramid s2026 + TCN + dual | 0.21371 | 0.26096 | 0.23734 | — | — | — | — | — | 0.18248 |
| regional s42 + dual | 0.20655 | 0.26198 | 0.23427 | — | — | — | — | — | 0.17374 |
| pyramid s2026 + TCN + verifiers | 0.20732 | 0.24714 | 0.22723 | 0.12297 | 0.18245 | 0.18800 | 0.16447 | 0.18958 | 0.15453 |
| regional s2026 + dual | 0.19789 | 0.25411 | 0.22600 | — | — | — | — | — | 0.17289 |
| regional_class s2026 + dual | 0.19710 | 0.25398 | 0.22554 | — | — | — | — | — | 0.18662 |
| regional s42 + TCN + verifiers | 0.20964 | 0.23555 | 0.22260 | 0.13243 | 0.21220 | 0.17716 | 0.17393 | 0.19340 | 0.17237 |
| regional s42 + verifiers | 0.20732 | 0.23534 | 0.22133 | 0.14082 | 0.20143 | 0.16536 | 0.16921 | 0.19005 | 0.14779 |
| regional_class s42 + TCN + verifiers | 0.20655 | 0.22645 | 0.21650 | 0.13199 | 0.21220 | 0.17578 | 0.17332 | 0.19059 | 0.17186 |
| regional s137 + verifiers | 0.20655 | 0.22410 | 0.21533 | 0.14280 | 0.17326 | 0.16633 | 0.16080 | 0.18261 | 0.13496 |
| regional s137 + TCN + verifiers | 0.18562 | 0.24350 | 0.21456 | 0.15870 | 0.19362 | 0.18523 | 0.17918 | 0.19333 | 0.13689 |
| pyramid s2026 + verifiers | 0.20356 | 0.22313 | 0.21335 | 0.11976 | 0.18138 | 0.16768 | 0.15627 | 0.17910 | 0.15366 |
| regional_class s42 + verifiers | 0.20657 | 0.21527 | 0.21092 | 0.13416 | 0.18077 | 0.16408 | 0.15967 | 0.18017 | 0.15515 |
| TCN 2026 + verifiers | 0.18695 | 0.23407 | 0.21051 | 0.11305 | 0.17529 | 0.15763 | 0.14866 | 0.17340 | 0.14717 |
| regional_class s137 + TCN + verifiers | 0.18562 | 0.23408 | 0.20985 | 0.14885 | 0.18433 | 0.16575 | 0.16631 | 0.18373 | 0.16670 |
| regional s2026 + TCN + verifiers | 0.18645 | 0.22731 | 0.20688 | 0.14228 | 0.18245 | 0.17703 | 0.16726 | 0.18311 | 0.15259 |
| regional_class s2026 + TCN + verifiers | 0.19423 | 0.21685 | 0.20554 | 0.14082 | 0.19362 | 0.17517 | 0.16987 | 0.18414 | 0.15892 |
| regional_class s42 | 0.19789 | 0.21220 | 0.20504 | 0.16722 | 0.16244 | 0.15668 | 0.16211 | 0.17929 | 0.16620 |
| regional_class s137 + verifiers | 0.19638 | 0.21173 | 0.20405 | 0.14233 | 0.18286 | 0.15335 | 0.15951 | 0.17733 | 0.12878 |
| regional s2026 + verifiers | 0.18847 | 0.21523 | 0.20185 | 0.14082 | 0.16352 | 0.15634 | 0.15356 | 0.17288 | 0.12899 |
| regional_class s2026 + verifiers | 0.19557 | 0.20353 | 0.19955 | 0.13981 | 0.17268 | 0.17489 | 0.16246 | 0.17730 | 0.14840 |
| regional s42 | 0.17539 | 0.21144 | 0.19342 | 0.15425 | 0.16374 | 0.14423 | 0.15407 | 0.16981 | 0.15918 |
| regional s137 | 0.14717 | 0.21371 | 0.18044 | 0.17384 | 0.13428 | 0.11701 | 0.14171 | 0.15720 | 0.13392 |
| regional_class s137 | 0.16467 | 0.19557 | 0.18012 | 0.16575 | 0.13514 | 0.14813 | 0.14967 | 0.16185 | 0.17096 |
| pyramid s2026 | 0.14717 | 0.21220 | 0.17968 | 0.14520 | 0.14243 | 0.15895 | 0.14886 | 0.16119 | 0.17085 |
| TCN 2026 | 0.16428 | 0.18562 | 0.17495 | 0.14722 | 0.16352 | 0.13033 | 0.14702 | 0.15819 | 0.12620 |
| regional_class s2026 | 0.15385 | 0.17416 | 0.16401 | 0.16664 | 0.17312 | 0.14864 | 0.16280 | 0.16328 | 0.15189 |
| regional s2026 | 0.12872 | 0.16372 | 0.14622 | 0.13655 | 0.15194 | 0.14668 | 0.14506 | 0.14552 | 0.16641 |

## How to read the model names

- **gru_base** trains a word decoder from scratch. **gru_transfer** starts with a recognition encoder. **concepts** also trains the network to predict which recurring words occur and masks 18% of decoder history tokens.
- **gru_bpe** uses subwords. **gru_lexicon** mixes six isolated sign examples into each 32-example batch.
- **Phrase retrieval** predicts language similarity from visual distances. **SegmentTFIDF** adds short sign embeddings. **SegmentOverlap** predicts word and character overlap. **AnatomyOverlap** uses that target without segment embeddings.
- **RankFusion** combines four rankings. **DecoderRank** scores the top 12 phrases using three neural decoders. **ConfidenceGate** allows the temporal CNN decoder to generate a sentence when retrieval agreement is weak.
- **Relative** normalizes each visual cue for each query against the training library. **Mixed** combines that with three original similarity models. **Decoder** adds conditional sentence scoring.
- **pyramid** pools motion at several time scales. **regional** projects each hand with shared weights and the upper body separately. **regional_class** also trains a cosine classifier. The s prefix indicates the random seed.

## Reproducibility

The [event log](events.jsonl) includes timestamps, seed, model settings, loss snapshots, fold metrics, and hashes. The [audit](audit.json) includes scores recomputed with the competition metric and output checksums. Source snapshots are in the source directory. [Previous benchmark](../dec18/comparison.md).
