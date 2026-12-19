# Pose study · complete local comparisons

Higher scores are better. Means give equal weight to each fold. A dash marks an unavailable combination. [Methods](METHODS.md) · [Main findings](RESULTS.md)


## Wrist disagreement

Separate hand and pose wrist estimates farther apart than 0.35 shoulder widths. Medians use the within-clip median distance, then the median across clips.

| Method | Tracked observations | Raw count | Corrected count | Raw rate | Corrected rate | Median before | Median after |
|---|---:|---:|---:|---:|---:|---:|---:|
| T1 train | 71568 | 550 | 550 | 0.00768 | 0.00768 | 0.06395 | 0.06395 |
| T1 test | 12281 | 12258 | 156 | 0.99813 | 0.01270 | 2.22090 | 0.06270 |
| T2 train | 243157 | 1028 | 1028 | 0.00423 | 0.00423 | 0.06449 | 0.06449 |
| T2 test | 17417 | 17374 | 28 | 0.99753 | 0.00161 | 2.03620 | 0.06526 |

## Model selection

One seed, two folds and equal weights. Selection applied separately to both tracks.

| Method | Clean F0 | Clean F1 | Shift F0 | Shift F1 | Mean |
|---|---:|---:|---:|---:|---:|
| T1 level ★ | 0.18811 | 0.16507 | 0.14812 | 0.19160 | 0.17323 |
| T1 jitter | 0.15918 | 0.17491 | 0.16028 | 0.17398 | 0.16709 |
| T1 smooth | 0.15927 | 0.16489 | 0.14960 | 0.16904 | 0.16070 |
| T1 anchor | 0.15835 | 0.16492 | 0.15930 | 0.19189 | 0.16861 |
| T2 level | 0.21523 | 0.22318 | 0.21445 | 0.21220 | 0.21626 |
| T2 jitter ★ | 0.20506 | 0.23445 | 0.21595 | 0.24621 | 0.22542 |
| T2 smooth | 0.22547 | 0.22731 | 0.21835 | 0.21527 | 0.22160 |
| T2 anchor | 0.19348 | 0.23513 | 0.19199 | 0.24558 | 0.21655 |

## Independent stress factors

Frozen seed 943 models, independent perturbations and a fixed duration estimate for translation. Tilt includes scale and translation. The final condition also hides both hands for a contiguous period.

| Method | Clean | Tilt | Corrected | Noise only | Tilt + noise | Corrected | With gap | Corrected |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 fold2 | 0.13560 | 0.05305 | 0.14176 | 0.13495 | 0.04817 | 0.12559 | 0.04253 | 0.12847 |
| T1 fold3 | 0.16726 | 0.06266 | 0.16703 | 0.16267 | 0.05831 | 0.15254 | 0.05297 | 0.12757 |
| T1 fold4 | 0.16851 | 0.05125 | 0.16737 | 0.16925 | 0.06199 | 0.14963 | 0.04246 | 0.13530 |
| T1 retro | 0.15164 | 0.05728 | 0.15158 | 0.14015 | 0.06026 | 0.13902 | 0.04651 | 0.12860 |
| T1 later | 0.15712 | 0.05565 | 0.15872 | 0.15562 | 0.05615 | 0.14259 | 0.04599 | 0.13044 |
| T2 fold2 | 0.14472 | 0.03756 | 0.15300 | 0.16188 | 0.02817 | 0.17416 | 0.03545 | 0.13448 |
| T2 fold3 | 0.20994 | 0.05896 | 0.19266 | 0.21068 | 0.05728 | 0.20361 | 0.05542 | 0.21371 |
| T2 fold4 | 0.17613 | 0.03655 | 0.17565 | 0.17690 | 0.03616 | 0.18658 | 0.02751 | 0.15952 |
| T2 retro | 0.18607 | 0.04725 | 0.18023 | 0.19949 | 0.04492 | 0.20319 | 0.03603 | 0.18282 |
| T2 later | 0.17693 | 0.04435 | 0.17377 | 0.18315 | 0.04054 | 0.18812 | 0.03946 | 0.16924 |

## Translation

The signer pool excludes each person from sentences and the dictionary. Those harder runs used one seed. All other rows average predictions from two training seeds per neural model.

| Method | F0 | F1 | F2 | F3 | F4 | Mean | F2–4 | Replay | Signer pool |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | 0.16834 | 0.20240 | 0.18106 | 0.18247 | 0.21254 | 0.18936 | 0.19203 | 0.17728 | 0.05492 |
| corrected | 0.16925 | 0.20230 | 0.17962 | 0.18453 | 0.20863 | 0.18887 | 0.19092 | 0.17147 | 0.05441 |
| trained | 0.17068 | 0.19701 | 0.16881 | 0.18347 | 0.19920 | 0.18384 | 0.18383 | 0.17590 | 0.05534 |
| mix | 0.17213 | 0.20013 | 0.17996 | 0.18553 | 0.20774 | 0.18910 | 0.19108 | 0.16942 | 0.05522 |
| broken | 0.05688 | 0.06048 | 0.06159 | 0.06475 | 0.07412 | 0.06356 | 0.06682 | 0.06710 | 0.03011 |
| fixed | 0.15402 | 0.19806 | 0.16629 | 0.18165 | 0.19151 | 0.17831 | 0.17982 | 0.15961 | 0.05167 |
| robust | 0.16372 | 0.20536 | 0.16923 | 0.18437 | 0.18551 | 0.18164 | 0.17970 | 0.18476 | 0.05548 |
| mixed_stress | 0.16300 | 0.20800 | 0.16695 | 0.18251 | 0.19580 | 0.18325 | 0.18175 | 0.18443 | 0.05499 |

## Translation quality

Component means and clip counts across 281 held-out translations.

| Method | BLEU-4 | ROUGE-L | chrF++ | Exact | No shared word | Right length | Repeated neighbors |
|---|---:|---:|---:|---:|---:|---:|---:|
| old | 0.03292 | 0.29657 | 0.29074 | 9 | 71 | 135 | 3 |
| corrected | 0.03234 | 0.29553 | 0.29090 | 9 | 72 | 131 | 3 |
| trained | 0.02733 | 0.29214 | 0.28420 | 9 | 74 | 124 | 3 |
| mix | 0.03215 | 0.29701 | 0.29045 | 9 | 72 | 129 | 3 |
| broken | 0.00000 | 0.08824 | 0.12364 | 0 | 195 | 103 | 0 |
| fixed | 0.02945 | 0.27743 | 0.27766 | 5 | 76 | 117 | 6 |
| robust | 0.03127 | 0.28237 | 0.28139 | 6 | 82 | 125 | 5 |
| mixed_stress | 0.03053 | 0.28586 | 0.28427 | 5 | 73 | 120 | 4 |

## Recognition

The first count covers 409 repeated-class queries. Mismatch counts hits when no correct reference shares the query’s one-wrist versus two-wrist visibility pattern.

| Method | F0 | F1 | F2 | F3 | F4 | Mean | F2–4 | Replay | Hits / 409 | Top 5 | Mismatch hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| old | 0.22700 | 0.24558 | 0.16396 | 0.20213 | 0.19750 | 0.20723 | 0.18786 | 0.18761 | 111 | 0.38142 | 10 |
| corrected | 0.22465 | 0.23426 | 0.17499 | 0.19429 | 0.20633 | 0.20690 | 0.19187 | 0.17381 | 111 | 0.37410 | 10 |
| trained | 0.21917 | 0.22731 | 0.17147 | 0.20143 | 0.21514 | 0.20691 | 0.19602 | 0.20626 | 111 | 0.37901 | 11 |
| mix | 0.21762 | 0.23601 | 0.17191 | 0.19214 | 0.19601 | 0.20274 | 0.18669 | 0.19796 | 109 | 0.37654 | 9 |
| broken | 0.07539 | 0.02600 | 0.04661 | 0.04645 | 0.02835 | 0.04456 | 0.04047 | 0.05723 | 24 | 0.13945 | 1 |
| fixed | 0.22384 | 0.24402 | 0.18165 | 0.20284 | 0.20864 | 0.21220 | 0.19771 | 0.18023 | 114 | 0.36923 | 11 |
| robust | 0.22700 | 0.20580 | 0.17088 | 0.19348 | 0.21752 | 0.20294 | 0.19396 | 0.20091 | 109 | 0.36923 | 11 |
| mixed_stress | 0.22616 | 0.23534 | 0.18317 | 0.19281 | 0.21512 | 0.21052 | 0.19703 | 0.19740 | 113 | 0.37167 | 11 |
| historical | 0.23668 | 0.24809 | 0.15657 | 0.24047 | 0.17428 | 0.21122 | 0.19044 | 0.19796 | 113 | 0.37654 | 7 |
| full | 0.24870 | 0.25869 | — | — | — | — | — | 0.19145 | — | — | — |
| legacy_clean | 0.19417 | 0.22477 | 0.19546 | 0.20284 | 0.16873 | 0.19719 | 0.18901 | 0.18335 | 106 | 0.34460 | 2 |
| ensemble_clean | 0.23601 | 0.22560 | 0.17485 | 0.21220 | 0.19595 | 0.20892 | 0.19433 | 0.19666 | 112 | 0.37164 | 5 |
| legacy_aligned | 0.19710 | 0.21449 | 0.19335 | 0.19281 | 0.17808 | 0.19516 | 0.18808 | 0.18002 | 105 | 0.34460 | 3 |
| ensemble_aligned | 0.21928 | 0.21527 | 0.17513 | 0.20284 | 0.18589 | 0.19968 | 0.18795 | 0.19203 | 107 | 0.37170 | 6 |
| legacy_stress | 0.20499 | 0.19552 | 0.17477 | 0.16352 | 0.17767 | 0.18329 | 0.17199 | 0.17995 | 99 | 0.33734 | 2 |
| ensemble_stress | 0.21928 | 0.21613 | 0.18218 | 0.20356 | 0.18459 | 0.20115 | 0.19011 | 0.19560 | 108 | 0.37413 | 5 |
| legacy_damaged | 0.02859 | 0.08042 | 0.07480 | 0.10854 | 0.04759 | 0.06799 | 0.07698 | 0.09143 | 37 | 0.16143 | 0 |
| ensemble_damaged | 0.06573 | 0.06229 | 0.07553 | 0.08275 | 0.04759 | 0.06678 | 0.06863 | 0.09186 | 36 | 0.16387 | 2 |
| core_damaged | 0.07539 | 0.09143 | 0.06492 | 0.08361 | 0.05521 | 0.07411 | 0.06791 | 0.11072 | 40 | 0.18588 | 2 |
| complete_damaged | 0.07567 | 0.09143 | — | — | — | — | — | 0.10365 | — | — | — |
| core_aligned | 0.22560 | 0.22630 | 0.18141 | 0.23340 | 0.19607 | 0.21256 | 0.20363 | 0.18319 | 114 | 0.37413 | 7 |
| core_fusion | 0.23782 | 0.22888 | 0.18206 | 0.23340 | 0.19537 | 0.21551 | 0.20361 | 0.18319 | 115 | 0.37413 | 8 |
| complete_aligned | 0.22560 | 0.22715 | — | — | — | — | — | 0.18514 | — | — | — |
| complete_fusion | 0.22888 | 0.23849 | — | — | — | — | — | 0.18319 | — | — | — |

## Signer and class exclusion

Recognition hit counts. Class exclusion adds one support per excluded class after training. Signer exclusion scores only supported queries. All use seed 943.

| Method | Queries | Clean old | Clean new | Shifted old | Aligned old | Aligned new | Aligned blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| strict0 | 53 | 15 | 16 | 2 | 16 | 15 | 16 |
| strict1 | 15 | 3 | 3 | 1 | 5 | 3 | 5 |
| strict2 | 141 | 35 | 35 | 10 | 36 | 33 | 38 |
| strict3 | 24 | 9 | 9 | 1 | 6 | 7 | 6 |
| strict total | 233 | 62 | 63 | 14 | 63 | 58 | 65 |
| novel0 | 48 | 9 | 7 | 1 | 7 | 7 | 7 |
| novel1 | 47 | 13 | 11 | 2 | 13 | 11 | 12 |
| novel2 | 50 | 6 | 7 | 1 | 8 | 8 | 7 |
| novel3 | 46 | 6 | 5 | 0 | 5 | 6 | 5 |
| novel4 | 48 | 8 | 9 | 0 | 7 | 10 | 10 |
| novel total | 239 | 42 | 39 | 4 | 40 | 42 | 41 |

## Official combined metric

Core density runs omit the BiLSTM consistently. Complete runs include it on the two available folds and replay. Compare within groups using the input conditions described in the methods.

| Method | F0 | F1 | F2 | F3 | F4 | Mean | F2–4 | Replay | F0–1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| density_damaged | 0.06613 | 0.07595 | 0.06325 | 0.07418 | 0.06466 | 0.06884 | 0.06736 | 0.08891 | 0.07104 |
| density_fixed | 0.18981 | 0.21218 | 0.17385 | 0.20752 | 0.19379 | 0.19543 | 0.19172 | 0.17140 | 0.20100 |
| density_fused | 0.20041 | 0.21844 | 0.17450 | 0.20795 | 0.19558 | 0.19938 | 0.19268 | 0.18381 | 0.20943 |
| complete_damaged | 0.06627 | 0.07595 | — | — | — | — | — | 0.08537 | 0.07111 |
| complete_fixed | 0.18981 | 0.21261 | — | — | — | — | — | 0.17238 | 0.20121 |
| complete_fused | 0.19594 | 0.22324 | — | — | — | — | — | 0.18381 | 0.20959 |
| frozen | 0.19767 | 0.22399 | 0.17251 | 0.19230 | 0.20502 | 0.19830 | 0.18994 | 0.18245 | 0.21083 |
| frozen_aligned | 0.19695 | 0.21828 | 0.17730 | 0.18941 | 0.20748 | 0.19789 | 0.19140 | 0.17264 | 0.20761 |
| retrained | 0.19492 | 0.21216 | 0.17014 | 0.19245 | 0.20717 | 0.19537 | 0.18992 | 0.19108 | 0.20354 |
| mix | 0.19487 | 0.21807 | 0.17594 | 0.18884 | 0.20188 | 0.19592 | 0.18888 | 0.18369 | 0.20647 |
| original_density | 0.20251 | 0.22524 | 0.16882 | 0.21147 | 0.19341 | 0.20029 | 0.19123 | 0.18762 | 0.21388 |
| full_density | 0.20852 | 0.23054 | — | — | — | — | — | 0.18436 | 0.21953 |
| ensemble | 0.19570 | 0.20770 | 0.17754 | 0.19418 | 0.19682 | 0.19439 | 0.18951 | 0.18073 | 0.20170 |
| legacy_before | 0.20218 | 0.21400 | 0.17796 | 0.19733 | 0.20425 | 0.19914 | 0.19318 | 0.18697 | 0.20809 |
| raw_stress | 0.06613 | 0.04324 | 0.05410 | 0.05560 | 0.05123 | 0.05406 | 0.05364 | 0.06216 | 0.05469 |
| corrected_stress | 0.18893 | 0.22104 | 0.17397 | 0.19224 | 0.20008 | 0.19525 | 0.18876 | 0.16992 | 0.20499 |
| trained_stress | 0.19536 | 0.20558 | 0.17005 | 0.18893 | 0.20151 | 0.19229 | 0.18683 | 0.19283 | 0.20047 |
| blend_stress | 0.19458 | 0.22167 | 0.17506 | 0.18766 | 0.20546 | 0.19689 | 0.18939 | 0.19092 | 0.20813 |
| ensemble_stress | 0.19114 | 0.21207 | 0.17456 | 0.19303 | 0.19019 | 0.19220 | 0.18593 | 0.19002 | 0.20160 |
| legacy_broken | 0.06130 | 0.06139 | 0.06856 | 0.07375 | 0.06085 | 0.06517 | 0.06772 | 0.07948 | 0.06134 |

## Paired 95% intervals

2,000 paired clip resamples per fold. The intervals describe the fitted systems on these clips. They omit model-selection, signer, random corruption and retraining uncertainty.

| Method | T1 low | T1 high | T2 low | T2 high | Joint low | Joint high |
|---|---:|---:|---:|---:|---:|---:|
| five · frozen to mix | -0.00317 | 0.00264 | -0.01390 | 0.00495 | -0.00727 | 0.00265 |
| five · original_density to ensemble | -0.00317 | 0.00264 | -0.02309 | 0.00022 | -0.01194 | 0.00004 |
| five · raw_stress to corrected_stress | 0.09641 | 0.13101 | 0.13807 | 0.19570 | 0.12249 | 0.15679 |
| five · corrected_stress to trained_stress | -0.00295 | 0.00928 | -0.01898 | 0.00083 | -0.00898 | 0.00291 |
| five · corrected_stress to blend_stress | 0.00037 | 0.00942 | -0.00708 | 0.00396 | -0.00200 | 0.00509 |
| five · corrected_stress to ensemble_stress | 0.00037 | 0.00942 | -0.02745 | 0.00425 | -0.01138 | 0.00464 |
| five · legacy_broken to ensemble_stress | 0.10087 | 0.13647 | 0.10685 | 0.16092 | 0.10973 | 0.14182 |
| five · density_damaged to density_fixed | 0.09641 | 0.13101 | 0.11120 | 0.16492 | 0.10885 | 0.14211 |
| five · density_fixed to density_fused | 0.00037 | 0.00942 | -0.00013 | 0.00551 | 0.00092 | 0.00646 |
| later · frozen to mix | -0.00425 | 0.00281 | -0.01198 | 0.01039 | -0.00655 | 0.00514 |
| later · original_density to ensemble | -0.00425 | 0.00281 | -0.01625 | 0.01127 | -0.00870 | 0.00556 |
| later · raw_stress to corrected_stress | 0.08767 | 0.13398 | 0.12108 | 0.19357 | 0.11263 | 0.15508 |
| later · corrected_stress to trained_stress | -0.00891 | 0.00795 | -0.01548 | 0.00878 | -0.00961 | 0.00579 |
| later · corrected_stress to blend_stress | -0.00433 | 0.00734 | -0.00767 | 0.00681 | -0.00424 | 0.00534 |
| later · corrected_stress to ensemble_stress | -0.00433 | 0.00734 | -0.02893 | 0.01417 | -0.01386 | 0.00770 |
| later · legacy_broken to ensemble_stress | 0.08955 | 0.13661 | 0.09051 | 0.15556 | 0.09662 | 0.13741 |
| later · density_damaged to density_fixed | 0.08767 | 0.13398 | 0.10183 | 0.17137 | 0.10261 | 0.14450 |
| later · density_fixed to density_fused | -0.00433 | 0.00734 | -0.00118 | 0.00120 | -0.00226 | 0.00366 |
| screen · frozen to mix | -0.00436 | 0.00551 | -0.02628 | 0.00641 | -0.01320 | 0.00396 |
| screen · original_density to ensemble | -0.00436 | 0.00551 | -0.04613 | -0.00437 | -0.02290 | -0.00143 |
| screen · full_density to ensemble | -0.00436 | 0.00551 | -0.05730 | -0.01417 | -0.02857 | -0.00648 |
| screen · raw_stress to corrected_stress | 0.09149 | 0.14186 | 0.13479 | 0.23099 | 0.12228 | 0.17642 |
| screen · corrected_stress to trained_stress | 0.00043 | 0.01720 | -0.03441 | -0.00289 | -0.01393 | 0.00430 |
| screen · corrected_stress to blend_stress | 0.00308 | 0.01673 | -0.01099 | 0.00271 | -0.00212 | 0.00810 |
| screen · corrected_stress to ensemble_stress | 0.00308 | 0.01673 | -0.04024 | 0.00504 | -0.01601 | 0.00796 |
| screen · legacy_broken to ensemble_stress | 0.10015 | 0.15197 | 0.10699 | 0.19810 | 0.11310 | 0.16457 |
| screen · density_damaged to density_fixed | 0.09149 | 0.14186 | 0.09684 | 0.18766 | 0.10420 | 0.15488 |
| screen · density_fixed to density_fused | 0.00308 | 0.01673 | 0.00047 | 0.01369 | 0.00294 | 0.01299 |
| screen · complete_damaged to complete_fixed | 0.09149 | 0.14186 | 0.09827 | 0.18840 | 0.10424 | 0.15485 |
| screen · complete_fixed to complete_fused | 0.00308 | 0.01673 | 0.00042 | 0.01389 | 0.00305 | 0.01327 |
| replay · frozen to mix | -0.02427 | 0.00447 | -0.01132 | 0.03166 | -0.01110 | 0.01366 |
| replay · original_density to ensemble | -0.02427 | 0.00447 | -0.01590 | 0.00185 | -0.01682 | 0.00116 |
| replay · full_density to ensemble | -0.02427 | 0.00447 | -0.00265 | 0.00301 | -0.01216 | 0.00240 |
| replay · raw_stress to corrected_stress | 0.06672 | 0.11838 | 0.07258 | 0.17432 | 0.07855 | 0.13767 |
| replay · corrected_stress to trained_stress | -0.00526 | 0.04783 | -0.00760 | 0.04823 | 0.00099 | 0.04068 |
| replay · corrected_stress to blend_stress | -0.00239 | 0.04854 | -0.00604 | 0.04149 | 0.00164 | 0.03705 |
| replay · corrected_stress to ensemble_stress | -0.00239 | 0.04854 | -0.00581 | 0.04001 | 0.00215 | 0.03700 |
| replay · legacy_broken to ensemble_stress | 0.07538 | 0.15159 | 0.05827 | 0.15619 | 0.07869 | 0.14112 |
| replay · density_damaged to density_fixed | 0.06672 | 0.11838 | 0.03203 | 0.12109 | 0.05792 | 0.11076 |
| replay · density_fixed to density_fused | -0.00239 | 0.04854 | -0.00077 | 0.00078 | -0.00119 | 0.02421 |
| replay · complete_damaged to complete_fixed | 0.06672 | 0.11838 | 0.03896 | 0.12996 | 0.06210 | 0.11474 |
| replay · complete_fixed to complete_fused | -0.00239 | 0.04854 | -0.00337 | 0.00000 | -0.00179 | 0.02345 |

## Local CSV checks

The comparator is the previous submission_density.csv. Every candidate has the required 174 rows.

| Method | Changed T1 | Changed T2 | Distinct T1 | Distinct T2 |
|---|---:|---:|---:|---:|
| [core](submission_pose_core.csv) | 50 | 104 | 50 | 108 |
| [geometry](submission_pose_geometry.csv) | 50 | 106 | 50 | 107 |
| [fusion](submission_pose_fusion.csv) | 50 | 105 | 50 | 106 |
| [aligned](submission_pose_aligned.csv) | 50 | 106 | 50 | 104 |
| [retrained](submission_pose_retrained.csv) | 50 | 110 | 50 | 106 |
| [mixed](submission_pose_mixed.csv) | 50 | 106 | 50 | 109 |
| [ensemble](submission_pose_ensemble.csv) | 50 | 107 | 50 | 108 |
