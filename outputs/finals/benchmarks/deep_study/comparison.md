# AIDA finals · numerical appendix

Local competition scores. Higher is better except for length error. Folds have equal weight. A dash means a run was unavailable. See the [methods](METHODS.md) and [decision](RESULTS.md).


## T1 learning curves

Mean on folds 0 and 1 at the indicated optimizer update. Seed 943 only. Final updates determined the choice.

| Model or split | 150 | 420 | 750 | 1050 | 1350 |
|---|---:|---:|---:|---:|---:|
| fixed | 0.14663 | 0.13460 | 0.14463 | 0.15209 | 0.15433 |
| variable | 0.12200 | 0.14234 | 0.15329 | 0.15284 | 0.15699 |
| adaptive | 0.13714 | 0.14721 | 0.15067 | 0.16308 | 0.16265 |

## T2 learning curves

Mean on folds 0 and 1 at the indicated optimizer update. Seed 943 only. Final updates determined the choice.

| Model or split | 150 | 450 | 900 | 1200 | 1500 |
|---|---:|---:|---:|---:|---:|
| dense | 0.16513 | 0.19894 | 0.19383 | 0.20825 | 0.20396 |
| memory | 0.15740 | 0.20785 | 0.20038 | 0.21051 | 0.20503 |
| restore | 0.16240 | 0.19171 | 0.20036 | 0.20772 | 0.21088 |

## Track 1 translation

The last column withholds signers from sentences only. The oracle uses reference lengths for diagnosis and is unavailable for submission.

| Model or split | F0 | F1 | F2 | F3 | F4 | F0–1 | F2–4 | Mean | Replay | Signer pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| previous | 0.14456 | 0.15759 | 0.14978 | 0.17018 | 0.15649 | 0.15108 | 0.15881 | 0.15572 | 0.16499 | 0.07189 |
| direct | 0.16275 | 0.20785 | 0.17952 | 0.18396 | 0.17896 | 0.18530 | 0.18081 | 0.18261 | 0.16932 | 0.07011 |
| blend | 0.16817 | 0.19574 | 0.17638 | 0.21024 | 0.17817 | 0.18195 | 0.18826 | 0.18574 | 0.16573 | 0.07476 |
| forest | 0.16644 | 0.17868 | 0.18032 | 0.18950 | 0.20941 | 0.17256 | 0.19308 | 0.18487 | 0.17472 | 0.06941 |
| length_search | 0.16834 | 0.20240 | 0.18106 | 0.18247 | 0.21254 | 0.18537 | 0.19203 | 0.18936 | 0.17728 | 0.06823 |
| switch | 0.15855 | 0.19918 | 0.15570 | 0.19759 | 0.19958 | 0.17887 | 0.18429 | 0.18212 | 0.15721 | 0.05881 |
| previous_switch | 0.14209 | 0.16279 | 0.15183 | 0.19487 | 0.18360 | 0.15244 | 0.17677 | 0.16704 | 0.15676 | 0.05594 |
| seed943 | 0.15487 | 0.17043 | 0.13560 | 0.16726 | 0.16851 | 0.16265 | 0.15712 | 0.15933 | 0.15164 | 0.06476 |
| seed287 | 0.15124 | 0.18615 | 0.16715 | 0.16110 | 0.17181 | 0.16869 | 0.16669 | 0.16749 | 0.16168 | 0.06285 |
| oracle_only | 0.17600 | 0.22336 | 0.17816 | 0.18820 | 0.22754 | 0.19968 | 0.19796 | 0.19865 | 0.19221 | 0.07326 |

## Track 1 text quality

Metric components are five-fold means. Counts cover 281 held-out sentences. New tokens were absent from the training sentences in that fold. Hits use clipped overlap without requiring the same position. Test unique counts distinct predictions out of 50.

| Model or split | BLEU-4 | ROUGE-L | chrF++ | Exact | Adjacent repeat | New tokens | New hits | Test unique |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| previous | 0.00684 | 0.25966 | 0.25028 | 2 | 7 | 75 | 9 | 50 |
| direct | 0.01924 | 0.29424 | 0.28880 | 7 | 6 | 233 | 24 | 50 |
| blend | 0.02888 | 0.29276 | 0.28786 | 5 | 6 | 138 | 20 | 50 |
| forest | 0.02490 | 0.29434 | 0.28870 | 5 | 4 | 229 | 22 | 50 |
| length_search | 0.03292 | 0.29657 | 0.29074 | 9 | 3 | 224 | 24 | 49 |
| switch | 0.05139 | 0.26937 | 0.26918 | 4 | 4 | 87 | 13 | 48 |
| previous_switch | 0.04629 | 0.24789 | 0.24717 | 3 | 2 | 29 | 3 | 47 |
| seed943 | 0.00000 | 0.26744 | 0.26367 | 4 | 10 | 268 | 17 | 50 |
| seed287 | 0.01883 | 0.27048 | 0.26271 | 3 | 5 | 275 | 19 | 50 |
| oracle_only | 0.04327 | 0.30384 | 0.30063 | 14 | 6 | 225 | 24 | — |

## Length error in words



| Model or split | Mean absolute error | Correct fraction | Within one | Replay error | Replay correct |
|---|---:|---:|---:|---:|---:|
| ridge | 0.92244 | 0.38772 | 0.79367 | 0.95520 | 0.30000 |
| forest | 0.74448 | 0.50182 | 0.86836 | 0.72111 | 0.48000 |
| mode | 0.65821 | 0.51228 | 0.87206 | 0.66000 | 0.52000 |

## Track 1 signer exclusions

One seed and the same duration predictor throughout. The last row scores all 281 outputs together.

| Model or split | Clips | Isolated clips left | Sentence exclusion | Both sources |
|---|---:|---:|---:|---:|
| group0 | 193 | 1182 | 0.05899 | 0.04731 |
| group1 | 40 | 1027 | 0.10040 | 0.09301 |
| group2 | 24 | 1195 | 0.06742 | 0.04529 |
| group3 | 22 | 1558 | 0.03569 | 0.02610 |
| group4 | 2 | 1437 | 0.19735 | 0.39149 |
| pooled | 281 | — | 0.06476 | 0.05443 |

## Word and character follow-up

The encoder and the predicted length stay fixed across these comparisons. Only seed 943 was used. Counts include both screen folds.

| Model or split | F0 | F1 | Mean | Outside vocabulary | Correct outside |
|---|---:|---:|---:|---:|---:|
| words | 0.15487 | 0.17043 | 0.16265 | 0 | 0 |
| characters | 0.09087 | 0.10951 | 0.10019 | 234 | 0 |
| fallback | 0.12372 | 0.13741 | 0.13057 | 192 | 0 |

## Length-matched translation swaps

The 500 random rotations preserve the predicted word count of each clip and exclude self matches. Singleton lengths are omitted.

| Model or split | Eligible clips | Correct pairing | Mean swapped | 97.5th percentile |
|---|---:|---:|---:|---:|
| fold0 | 55 | 0.17123 | 0.03839 | 0.05065 |
| fold1 | 56 | 0.20240 | 0.04106 | 0.05124 |
| fold2 | 55 | 0.18434 | 0.03058 | 0.03941 |
| fold3 | 56 | 0.18247 | 0.04132 | 0.05127 |
| fold4 | 54 | 0.21181 | 0.03377 | 0.04397 |
| retro | 49 | 0.17690 | 0.03478 | 0.04506 |

## Track 2 recognition

Previous and blend omit the BiLSTM consistently. Complete includes it only where available. The first count covers 409 queries and the replay has 123.

| Model or split | F0 | F1 | F2 | F3 | F4 | F0–1 | F2–4 | Mean | Replay | Top 5 mean | Correct | Replay hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| seed943 | 0.20654 | 0.21523 | 0.14423 | 0.20849 | 0.19595 | 0.21088 | 0.18289 | 0.19409 | 0.19366 | 0.35703 | 105 | 31 |
| linear943 | 0.19609 | 0.21369 | 0.14472 | 0.19783 | 0.22725 | 0.20489 | 0.18993 | 0.19591 | 0.19743 | 0.35212 | 106 | 32 |
| seed287 | 0.19629 | 0.22226 | 0.16872 | 0.19348 | 0.18714 | 0.20927 | 0.18311 | 0.19358 | 0.17629 | 0.36923 | 104 | 29 |
| linear287 | 0.19475 | 0.23389 | 0.15811 | 0.20213 | 0.19531 | 0.21432 | 0.18518 | 0.19684 | 0.20812 | 0.36188 | 106 | 34 |
| new | 0.21754 | 0.24439 | 0.15511 | 0.20135 | 0.19678 | 0.23096 | 0.18441 | 0.20303 | 0.17918 | 0.37167 | 109 | 29 |
| linear | 0.22560 | 0.23580 | 0.14521 | 0.20135 | 0.21671 | 0.23070 | 0.18776 | 0.20493 | 0.18780 | 0.36679 | 110 | 31 |
| previous | 0.22547 | 0.24508 | 0.17223 | 0.20284 | 0.17613 | 0.23528 | 0.18373 | 0.20435 | 0.18409 | 0.36914 | 110 | 30 |
| blend | 0.22560 | 0.22801 | 0.15600 | 0.23173 | 0.17428 | 0.22681 | 0.18734 | 0.20312 | 0.19698 | 0.38145 | 109 | 32 |
| complete | 0.24809 | 0.25571 | — | — | — | 0.25190 | — | — | 0.18892 | — | — | 31 |
| complete_blend | 0.23624 | 0.23849 | — | — | — | 0.23736 | — | — | 0.19796 | — | — | 32 |
| scaled | 0.22700 | 0.24558 | 0.16396 | 0.20213 | 0.19750 | 0.23629 | 0.18786 | 0.20723 | 0.18761 | 0.38142 | 111 | 30 |
| previous_scaled | 0.23668 | 0.24809 | 0.15657 | 0.24047 | 0.17428 | 0.24238 | 0.19044 | 0.21122 | 0.19796 | 0.37654 | 113 | 32 |
| complete_scaled | 0.24870 | 0.25869 | — | — | — | 0.25370 | — | — | 0.19145 | — | — | 31 |

## Track 2 wrist visibility

One wrist missing means at least one wrist was absent throughout a clip. Both seen allows detections at different times. The final pair covers queries where no same-label reference shares this binary state.

| Model or split | One wrist missing | Correct | Both seen | Correct | No matching visibility | Correct |
|---|---:|---:|---:|---:|---:|---:|
| previous | 242 | 68 | 167 | 42 | 153 | 5 |
| new | 242 | 69 | 167 | 40 | 153 | 9 |
| blend | 242 | 69 | 167 | 40 | 153 | 6 |
| linear | 242 | 70 | 167 | 40 | 153 | 9 |

## Track 2 unseen classes

Each held-out class supplies one reference after fitting. All 1,498 labels compete. Previous uses the four earlier novel-class models. The full ensemble has no equivalent on this split.

| Model or split | F0 | F1 | F2 | F3 | F4 | Mean | Correct | Queries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| seed943 | 0.12040 | 0.22696 | 0.10530 | 0.06605 | 0.11884 | 0.12751 | 42 | 239 |
| linear943 | 0.08529 | 0.19019 | 0.11686 | 0.06573 | 0.11884 | 0.11538 | 39 | 239 |
| seed287 | 0.13235 | 0.18849 | 0.07425 | 0.08306 | 0.14572 | 0.12477 | 42 | 239 |
| linear287 | 0.10326 | 0.19001 | 0.08885 | 0.08261 | 0.18152 | 0.12925 | 43 | 239 |
| new | 0.13357 | 0.20756 | 0.07600 | 0.06542 | 0.17045 | 0.13060 | 43 | 239 |
| linear | 0.11814 | 0.20756 | 0.07425 | 0.06542 | 0.17045 | 0.12716 | 42 | 239 |
| previous | 0.07210 | 0.17089 | 0.12321 | 0.08600 | 0.11810 | 0.11406 | 39 | 239 |
| blend | 0.11741 | 0.21220 | 0.09966 | 0.08503 | 0.17045 | 0.13695 | 45 | 239 |

## Track 2 signer exclusions

Only signs with another reference can be evaluated. Each signer has a different set of supported labels. Hits are additive, macro F1 is not.

| Model or split | Queries | Labels | Tuple hits | New hits | Average hits | Tuple score | New score | Average score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| strict0 | 53 | 915 | 15 | 12 | 15 | 0.21797 | 0.17057 | 0.21321 |
| strict1 | 15 | 1056 | 2 | 2 | 3 | 0.10133 | 0.09778 | 0.15500 |
| strict2 | 141 | 1330 | 30 | 34 | 37 | 0.16076 | 0.18345 | 0.20428 |
| strict3 | 24 | 1373 | 8 | 8 | 8 | 0.25333 | 0.25641 | 0.25641 |
| Total | 233 | — | 55 | 56 | 63 | — | — | — |

## Reference-density correction on difficult splits

The two rows use different controls. The class test uses the prior four-model ensemble. The signer test uses the prior tuple encoder alone.

| Model or split | Queries | Previous hits | Unscaled blend | Scaled alone | Scaled blend |
|---|---:|---:|---:|---:|---:|
| classes | 239 | 39 | 45 | 41 | 44 |
| signers | 233 | 55 | 63 | 62 | 62 |

## Joint metric

Each pair lists translation first and recognition second. Only the complete variants match the exported recognition systems on folds 0 and 1 and replay.

| Model or split | F0 | F1 | F2 | F3 | F4 | F0–1 | F2–4 | Mean | Replay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| previous+previous | 0.18502 | 0.20134 | 0.16100 | 0.18651 | 0.16631 | 0.19318 | 0.17127 | 0.18004 | 0.17454 |
| previous_switch+previous | 0.18378 | 0.20394 | 0.16203 | 0.19885 | 0.17987 | 0.19386 | 0.18025 | 0.18569 | 0.17042 |
| direct+previous | 0.19411 | 0.22647 | 0.17588 | 0.19340 | 0.17755 | 0.21029 | 0.18227 | 0.19348 | 0.17670 |
| blend+previous | 0.19682 | 0.22041 | 0.17430 | 0.20654 | 0.17715 | 0.20862 | 0.18600 | 0.19505 | 0.17491 |
| length_search+previous | 0.19690 | 0.22374 | 0.17665 | 0.19265 | 0.19434 | 0.21032 | 0.18788 | 0.19686 | 0.18068 |
| switch+previous | 0.19201 | 0.22213 | 0.16397 | 0.20022 | 0.18786 | 0.20707 | 0.18401 | 0.19324 | 0.17065 |
| previous+blend | 0.18508 | 0.19280 | 0.15289 | 0.20095 | 0.16538 | 0.18894 | 0.17307 | 0.17942 | 0.18098 |
| previous_switch+blend | 0.18385 | 0.19540 | 0.15392 | 0.21330 | 0.17894 | 0.18962 | 0.18205 | 0.18508 | 0.17687 |
| direct+blend | 0.19418 | 0.21793 | 0.16776 | 0.20784 | 0.17662 | 0.20605 | 0.18407 | 0.19287 | 0.18315 |
| blend+blend | 0.19688 | 0.21188 | 0.16619 | 0.22098 | 0.17623 | 0.20438 | 0.18780 | 0.19443 | 0.18135 |
| length_search+blend | 0.19697 | 0.21520 | 0.16853 | 0.20710 | 0.19341 | 0.20609 | 0.18968 | 0.19624 | 0.18713 |
| switch+blend | 0.19207 | 0.21360 | 0.15585 | 0.21466 | 0.18693 | 0.20284 | 0.18581 | 0.19262 | 0.17709 |
| previous+new | 0.18105 | 0.20099 | 0.15244 | 0.18576 | 0.17663 | 0.19102 | 0.17161 | 0.17938 | 0.17208 |
| previous_switch+new | 0.17982 | 0.20359 | 0.15347 | 0.19811 | 0.19019 | 0.19170 | 0.18059 | 0.18503 | 0.16797 |
| direct+new | 0.19015 | 0.22612 | 0.16731 | 0.19265 | 0.18787 | 0.20813 | 0.18261 | 0.19282 | 0.17425 |
| blend+new | 0.19285 | 0.22006 | 0.16574 | 0.20579 | 0.18748 | 0.20646 | 0.18634 | 0.19439 | 0.17245 |
| length_search+new | 0.19294 | 0.22339 | 0.16809 | 0.19191 | 0.20466 | 0.20817 | 0.18822 | 0.19620 | 0.17823 |
| switch+new | 0.18804 | 0.22179 | 0.15540 | 0.19947 | 0.19818 | 0.20491 | 0.18435 | 0.19258 | 0.16819 |
| previous+previous_scaled | 0.19062 | 0.20284 | 0.15317 | 0.20532 | 0.16538 | 0.19673 | 0.17463 | 0.18347 | 0.18147 |
| previous_switch+previous_scaled | 0.18939 | 0.20544 | 0.15420 | 0.21767 | 0.17894 | 0.19741 | 0.18360 | 0.18913 | 0.17736 |
| direct+previous_scaled | 0.19972 | 0.22797 | 0.16805 | 0.21221 | 0.17662 | 0.21384 | 0.18563 | 0.19691 | 0.18364 |
| blend+previous_scaled | 0.20242 | 0.22192 | 0.16648 | 0.22535 | 0.17623 | 0.21217 | 0.18935 | 0.19848 | 0.18184 |
| length_search+previous_scaled | 0.20251 | 0.22524 | 0.16882 | 0.21147 | 0.19341 | 0.21388 | 0.19123 | 0.20029 | 0.18762 |
| switch+previous_scaled | 0.19761 | 0.22364 | 0.15614 | 0.21903 | 0.18693 | 0.21063 | 0.18737 | 0.19667 | 0.17758 |
| previous+complete | 0.19633 | 0.20665 | — | — | — | 0.20149 | — | — | 0.17695 |
| previous_switch+complete | 0.19509 | 0.20925 | — | — | — | 0.20217 | — | — | 0.17284 |
| direct+complete | 0.20542 | 0.23178 | — | — | — | 0.21860 | — | — | 0.17912 |
| blend+complete | 0.20813 | 0.22572 | — | — | — | 0.21693 | — | — | 0.17732 |
| length_search+complete | 0.20821 | 0.22905 | — | — | — | 0.21863 | — | — | 0.18310 |
| switch+complete | 0.20332 | 0.22745 | — | — | — | 0.21538 | — | — | 0.17306 |
| previous+complete_blend | 0.19040 | 0.19804 | — | — | — | 0.19422 | — | — | 0.18147 |
| previous_switch+complete_blend | 0.18916 | 0.20064 | — | — | — | 0.19490 | — | — | 0.17736 |
| direct+complete_blend | 0.19950 | 0.22317 | — | — | — | 0.21133 | — | — | 0.18364 |
| blend+complete_blend | 0.20220 | 0.21711 | — | — | — | 0.20966 | — | — | 0.18184 |
| length_search+complete_blend | 0.20229 | 0.22044 | — | — | — | 0.21136 | — | — | 0.18762 |
| switch+complete_blend | 0.19739 | 0.21884 | — | — | — | 0.20811 | — | — | 0.17758 |
| previous+complete_scaled | 0.19663 | 0.20814 | — | — | — | 0.20239 | — | — | 0.17822 |
| previous_switch+complete_scaled | 0.19540 | 0.21074 | — | — | — | 0.20307 | — | — | 0.17410 |
| direct+complete_scaled | 0.20573 | 0.23327 | — | — | — | 0.21950 | — | — | 0.18038 |
| blend+complete_scaled | 0.20844 | 0.22722 | — | — | — | 0.21783 | — | — | 0.17859 |
| length_search+complete_scaled | 0.20852 | 0.23054 | — | — | — | 0.21953 | — | — | 0.18436 |
| switch+complete_scaled | 0.20363 | 0.22894 | — | — | — | 0.21628 | — | — | 0.17433 |

## Paired uncertainty

Central 95% intervals from 2,000 within-fold paired clip resamples. T1 compares against previous. T2 compares the blend against previous for five and check, or complete for two and replay. Joint changes both tasks. If T2 stays fixed, divide both T1 endpoints by two for the joint change.

| Model or split | T1 low | T1 high | T2 low | T2 high | Joint low | Joint high |
|---|---:|---:|---:|---:|---:|---:|
| five · direct | 0.01169 | 0.04028 | -0.01719 | 0.01501 | 0.00155 | 0.02325 |
| five · blend | 0.01598 | 0.04049 | -0.01719 | 0.01501 | 0.00311 | 0.02373 |
| five · length_search | 0.01702 | 0.04718 | -0.01719 | 0.01501 | 0.00435 | 0.02662 |
| five · switch | 0.00737 | 0.04300 | -0.01719 | 0.01501 | -0.00020 | 0.02346 |
| check · direct | 0.00453 | 0.03955 | -0.01623 | 0.02280 | -0.00067 | 0.02589 |
| check · blend | 0.01319 | 0.04244 | -0.01623 | 0.02280 | 0.00350 | 0.02788 |
| check · length_search | 0.01330 | 0.05164 | -0.01623 | 0.02280 | 0.00359 | 0.03176 |
| check · switch | 0.00018 | 0.04775 | -0.01623 | 0.02280 | -0.00166 | 0.02875 |
| two · direct | 0.00816 | 0.05778 | -0.04293 | 0.01441 | -0.00967 | 0.02806 |
| two · blend | 0.00840 | 0.05032 | -0.04293 | 0.01441 | -0.01026 | 0.02526 |
| two · length_search | 0.00916 | 0.05740 | -0.04293 | 0.01441 | -0.00931 | 0.02799 |
| two · switch | 0.00338 | 0.05228 | -0.04293 | 0.01441 | -0.01184 | 0.02554 |
| retro · direct | -0.01826 | 0.02704 | -0.01537 | 0.03013 | -0.00936 | 0.02294 |
| retro · blend | -0.01480 | 0.01610 | -0.01537 | 0.03013 | -0.00914 | 0.01824 |
| retro · length_search | -0.01037 | 0.03485 | -0.01537 | 0.03013 | -0.00535 | 0.02723 |
| retro · switch | -0.02571 | 0.01082 | -0.01537 | 0.03013 | -0.01413 | 0.01511 |

## Exploratory density adjustment

Same draws as above, using the density-adjusted recognition blend and length search. This additional method was proposed after the original comparisons.

| Model or split | T2 low | T2 high | Joint low | Joint high |
|---|---:|---:|---:|---:|
| five | -0.00880 | 0.02182 | 0.00822 | 0.03001 |
| check | -0.01234 | 0.02541 | 0.00540 | 0.03310 |
| two | -0.02602 | 0.02786 | -0.00112 | 0.03486 |
| retro | -0.01968 | 0.02224 | -0.00769 | 0.02367 |

The density blend fixed 12 errors and lost 9 correct labels. Its sign-clustered accuracy interval was -0.01687 to +0.03202.

Resampling 170 sign labels as clusters 5,000 times gave a 95% accuracy change interval from -0.02920 to +0.02410. The unadjusted blend fixed 11 errors and lost 12 correct labels. Intervals condition on the fitted models and exclude model-selection uncertainty.
