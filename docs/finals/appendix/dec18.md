# Finals experiment log

Higher is better. A dash means no matching result. Each row uses the latest recorded run for that recipe.
Folds 0 and 1 screen models. Folds 2 to 4 check other clips. Retro replays the former semifinal test and overlaps with the folds.
The two verifiers compare hand anatomy and motion. The original dual candidate combines both with BiLSTM.
All uses every available training clip. One uses one random example per class for the new encoder and its reference set. In combinations, previously trained components keep their original data. New encoders averages BiGRU, DilatedTCN and ConvAttention. 3 encoders averages BiLSTM, Transformer and Squeezeformer. 5 encoders adds QuartzNet and region-aware ST-GCN.
A plus sign combines locally scaled model scores. Dual adds BiLSTM and the two verifiers. Folds 2–4 have no matching BiLSTM checkpoint. The default seed is 42. Three-seed rows average predictions across 42, 137 and 2026 before scoring.
Recognition keeps one-shot classes in training. Translation uses shuffled five-fold splits. Prior best-epoch checkpoints used their validation fold for selection.

## T2

| Recipe | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Retro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DilatedTCN s2026 + dual | 0.23668 | 0.26911 | 0.25289 | — | — | — | — | 0.17064 |
| BiGRU s2026 + dual | 0.21681 | 0.26748 | 0.24215 | — | — | — | — | 0.16801 |
| DilatedTCN s137 + dual | 0.21595 | 0.26806 | 0.24201 | — | — | — | — | 0.16853 |
| DilatedTCN all + dual | 0.19557 | 0.28505 | 0.24031 | — | — | — | — | 0.15798 |
| DilatedTCN s42 + dual | 0.19557 | 0.28505 | 0.24031 | — | — | — | — | 0.15798 |
| New encoders all + dual | 0.19486 | 0.28474 | 0.23980 | — | — | — | — | 0.17331 |
| BiGRU all + dual | 0.20356 | 0.27506 | 0.23931 | — | — | — | — | 0.17491 |
| BiGRU s42 + dual | 0.20356 | 0.27506 | 0.23931 | — | — | — | — | 0.17491 |
| GRU and TCN 3 seeds + dual | 0.20580 | 0.26423 | 0.23501 | — | — | — | — | 0.16822 |
| DilatedTCN 3 seeds + dual | 0.19567 | 0.26749 | 0.23158 | — | — | — | — | 0.16863 |
| BiGRU 3 seeds + dual | 0.19710 | 0.26539 | 0.23124 | — | — | — | — | 0.16883 |
| BiGRU s137 + dual | 0.19567 | 0.26481 | 0.23024 | — | — | — | — | 0.14882 |
| ConvAttention all + dual | 0.19718 | 0.25419 | 0.22568 | — | — | — | — | 0.16084 |
| Original dual | 0.17328 | 0.25811 | 0.21569 | — | — | — | — | 0.14271 |
| bilstm + verifiers | 0.17328 | 0.25811 | 0.21569 | — | — | — | — | 0.14271 |
| 3 encoders + verifiers | 0.20580 | 0.22416 | 0.21498 | — | — | — | — | 0.14732 |
| DilatedTCN 3 seeds + verifiers | 0.18695 | 0.23523 | 0.21109 | 0.12014 | 0.19348 | 0.17565 | 0.16309 | 0.16148 |
| transformer + verifiers | 0.20890 | 0.21298 | 0.21094 | — | — | — | — | 0.13644 |
| DilatedTCN all + verifiers | 0.17627 | 0.24466 | 0.21046 | 0.12123 | 0.18478 | 0.17503 | 0.16035 | 0.14882 |
| GRU and TCN 3 seeds + verifiers | 0.17627 | 0.23358 | 0.20492 | 0.11305 | 0.18349 | 0.16501 | 0.15385 | 0.15981 |
| BiGRU 3 seeds + verifiers | 0.17504 | 0.23426 | 0.20465 | 0.11559 | 0.19281 | 0.14568 | 0.15136 | 0.16148 |
| quartznet + verifiers | 0.18392 | 0.22006 | 0.20199 | — | — | — | — | — |
| New encoders all + verifiers | 0.17627 | 0.22394 | 0.20010 | 0.12128 | 0.17120 | 0.16501 | 0.15250 | 0.15541 |
| 5 encoders + verifiers | 0.18349 | 0.21613 | 0.19981 | — | — | — | — | — |
| region_stgcn + verifiers | 0.16484 | 0.23358 | 0.19921 | — | — | — | — | — |
| ConvAttention all + verifiers | 0.17477 | 0.22323 | 0.19900 | 0.14169 | 0.18223 | 0.15601 | 0.15998 | 0.16164 |
| BiGRU all + verifiers | 0.17689 | 0.21296 | 0.19493 | 0.12377 | 0.17120 | 0.14617 | 0.14704 | 0.16791 |
| GRU and TCN 3 seeds | 0.15539 | 0.23340 | 0.19440 | 0.15457 | 0.17182 | 0.15763 | 0.16134 | 0.14930 |
| squeezeformer + verifiers | 0.18448 | 0.20419 | 0.19434 | — | — | — | — | 0.12935 |
| DilatedTCN 3 seeds | 0.15681 | 0.22465 | 0.19073 | 0.14520 | 0.16406 | 0.15077 | 0.15334 | 0.15641 |
| New encoders all | 0.15700 | 0.22304 | 0.19002 | 0.15499 | 0.16119 | 0.14666 | 0.15428 | 0.17308 |
| offline_bilstm + verifiers | 0.17539 | 0.20189 | 0.18864 | — | — | — | — | — |
| BiGRU one + dual | 0.14820 | 0.22630 | 0.18725 | — | — | — | — | 0.09834 |
| DilatedTCN all | 0.14472 | 0.22148 | 0.18310 | 0.12424 | 0.13514 | 0.13507 | 0.13148 | 0.15968 |
| Two verifiers | 0.16575 | 0.19214 | 0.17895 | 0.11553 | 0.12645 | 0.12485 | 0.12228 | 0.11358 |
| New encoders one + dual | 0.14916 | 0.20655 | 0.17786 | — | — | — | — | 0.09150 |
| ConvAttention all | 0.14768 | 0.20657 | 0.17712 | 0.14352 | 0.15446 | 0.11848 | 0.13882 | 0.13569 |
| Previous public recipe | 0.13243 | 0.21688 | 0.17466 | — | — | — | — | 0.10979 |
| BiGRU 3 seeds | 0.14519 | 0.20356 | 0.17437 | 0.16243 | 0.16352 | 0.14666 | 0.15754 | 0.14964 |
| ConvAttention one + dual | 0.15700 | 0.18764 | 0.17232 | — | — | — | — | 0.09164 |
| BiGRU all | 0.15738 | 0.18328 | 0.17033 | 0.14472 | 0.16209 | 0.12771 | 0.14484 | 0.16356 |
| DilatedTCN one + dual | 0.12903 | 0.20732 | 0.16818 | — | — | — | — | 0.08936 |
| 5 encoders | 0.13301 | 0.19599 | 0.16450 | — | — | — | — | — |
| bilstm | 0.12702 | 0.19057 | 0.15880 | — | — | — | — | 0.09556 |
| BiLSTM single speed online | 0.12702 | 0.18982 | 0.15842 | — | — | — | — | — |
| 3 encoders | 0.11696 | 0.19847 | 0.15771 | — | — | — | — | 0.09058 |
| quartznet | 0.12749 | 0.18317 | 0.15533 | — | — | — | — | — |
| Episodic CNN | 0.12361 | 0.17905 | 0.15133 | — | — | — | — | 0.13518 |
| transformer | 0.11726 | 0.16340 | 0.14033 | — | — | — | — | 0.07717 |
| squeezeformer | 0.11775 | 0.16009 | 0.13892 | — | — | — | — | 0.07505 |
| BiLSTM single speed offline | 0.11715 | 0.15697 | 0.13706 | — | — | — | — | — |
| offline_bilstm | 0.11715 | 0.15697 | 0.13706 | — | — | — | — | — |
| New encoders one | 0.09810 | 0.15552 | 0.12681 | 0.09841 | 0.08782 | 0.07190 | 0.08605 | 0.07043 |
| ConvAttention one + verifiers | 0.10219 | 0.14768 | 0.12493 | 0.08936 | 0.14616 | 0.10146 | 0.11233 | 0.06684 |
| region_stgcn | 0.10099 | 0.14522 | 0.12311 | — | — | — | — | — |
| DilatedTCN one | 0.09891 | 0.14567 | 0.12229 | 0.09873 | 0.08878 | 0.07022 | 0.08591 | 0.07917 |
| BiGRU one | 0.08996 | 0.15385 | 0.12190 | 0.10605 | 0.07792 | 0.06141 | 0.08179 | 0.07334 |
| ConvAttention one | 0.08730 | 0.14717 | 0.11723 | 0.09873 | 0.10715 | 0.07213 | 0.09267 | 0.07093 |
| BiGRU one + verifiers | 0.09258 | 0.13886 | 0.11572 | 0.06739 | 0.15487 | 0.10080 | 0.10769 | 0.07415 |
| DilatedTCN one + verifiers | 0.09258 | 0.13694 | 0.11476 | 0.07489 | 0.15539 | 0.09194 | 0.10740 | 0.07331 |
| New encoders one + verifiers | 0.08332 | 0.13648 | 0.10990 | 0.07045 | 0.15539 | 0.09224 | 0.10603 | 0.07971 |

## T1

| Recipe | F0 | F1 | Mean 0–1 | F2 | F3 | F4 | Mean 2–4 | Retro |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| squeezeformer | 0.10091 | 0.12939 | 0.11515 | — | — | — | — | — |
| Squeezeformer weighted consensus | 0.10091 | 0.12931 | 0.11511 | — | — | — | — | — |
| 5 translators consensus | 0.09880 | 0.12866 | 0.11373 | — | — | — | — | — |
| 3 translators consensus | 0.09925 | 0.11943 | 0.10934 | — | — | — | — | — |
| Nearest sentence | 0.08870 | 0.10734 | 0.09802 | 0.09326 | 0.10399 | 0.12600 | 0.10775 | — |
| transformer | 0.06830 | 0.11472 | 0.09151 | — | — | — | — | — |
| Five nearest sentences consensus | 0.08325 | 0.08600 | 0.08462 | 0.05891 | 0.09504 | 0.07137 | 0.07510 | — |
| bilstm | 0.07202 | 0.09722 | 0.08462 | — | — | — | — | — |
| region_stgcn | 0.05122 | 0.07703 | 0.06412 | — | — | — | — | — |
| quartznet | 0.05520 | 0.06787 | 0.06154 | — | — | — | — | — |
| Squeezeformer last epoch control | — | — | — | 0.08652 | 0.07655 | — | — | — |
| Squeezeformer last epoch masked | — | — | — | 0.09511 | 0.08078 | — | — | — |

## Files

events.jsonl records configurations, split hashes, source checkpoints, training losses, metrics, errors and timestamps. The NPZ files hold local scores for reproducing comparisons. Only local metrics are shown.
