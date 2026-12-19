# Figure index

Use SVG to edit labels and colors, PDF for vector artwork or PNG for document editors. The first 16 figures use the values in figure_data.json. Run python figures.py with NumPy and Matplotlib installed to redraw all 18. Figures 17 and 18 are diagrams. Sources are relative to the original AIDA workspace, primarily outputs/finals/benchmarks.

## 01 / Public leaderboard milestones

Finals only · selected submissions reported by Team 32 bit

Source — Team-provided Kaggle scores, 19 Dec 2026. Rows represent separate submissions.

[SVG](figures/01_public.svg) · [PDF](figures/01_public.pdf) · [PNG](figures/01_public.png)

## 02 / How much training support was available?

Count and share of each population · training data only

Source — train_t1.csv, train_t2.csv, deep_study/RESULTS.md. Word counts use five-fold splits.

[SVG](figures/02_support.svg) · [PDF](figures/02_support.pdf) · [PNG](figures/02_support.png)

## 03 / Live augmentation beat four stored variants

BiLSTM recognition · identical validation clips · higher is better

Source — offline_bilstm/comparison.json. Best validation checkpoint per fold.

[SVG](figures/03_augmentation.svg) · [PDF](figures/03_augmentation.pdf) · [PNG](figures/03_augmentation.png)

## 04 / From sentence retrieval to word generation

Track 1 · five-fold mean and former semifinal replay

Source — translation_lab, stream_lab, transfer_lab and deep_study results, warp_study/cross.json.

[SVG](figures/04_translation.svg) · [PDF](figures/04_translation.pdf) · [PNG](figures/04_translation.png)

## 05 / Recognition improved through reference matching

Track 2 · mean over five folds with repeated labels

Source — dec18/candidates.md, translation_lab, deep_study, warp_study. The first three rows use seed 42.

[SVG](figures/05_recognition.svg) · [PDF](figures/05_recognition.pdf) · [PNG](figures/05_recognition.png)

## 06 / Two wrist estimates rarely agreed on test clips

Visible wrist pairs more than 0.35 shoulder widths apart · percentage

Source — pose_study/T1_geometry.json and T2_geometry.json. This diagnostic has no target labels.

[SVG](figures/06_wrist.svg) · [PDF](figures/06_wrist.pdf) · [PNG](figures/06_wrist.png)

## 07 / Alignment recovered much of the simulated loss

Earlier density ensemble · same held-out queries and references

Source — pose_study/paired.json. Each task contributes one half of the combined score.

[SVG](figures/07_alignment.svg) · [PDF](figures/07_alignment.pdf) · [PNG](figures/07_alignment.png)

## 08 / How much footage did each crop remove?

Frame-weighted rates · second crop uses the remaining frames as its denominator

Source — hold_study/T1_trim.npz and T2_trim.npz. Rates have different denominators and should not be added.

[SVG](figures/08_edges.svg) · [PDF](figures/08_edges.pdf) · [PNG](figures/08_edges.png)

## 09 / Dynamic time warping helped direct matching

Track 2 · same learned vectors and references · five-fold averages

Source — hold_study/scores.json. Direct frame matchers, excluding the previous ensemble.

[SVG](figures/09_timing.svg) · [PDF](figures/09_timing.pdf) · [PNG](figures/09_timing.png)

## 10 / The strongest method depends on the test

Combined score · each column is a separate local evaluation

Source — warp_study/summary.json and cross.json. Cross was selected after viewing the five-fold results.

[SVG](figures/10_finalists.svg) · [PDF](figures/10_finalists.pdf) · [PNG](figures/10_finalists.png)

## 11 / Cross varied substantially across folds

Original validation clips · equal-weight fold mean

Source — warp_study/cross.json, checked against the official scorer. These folds overlap earlier experiments.

[SVG](figures/11_folds.svg) · [PDF](figures/11_folds.pdf) · [PNG](figures/11_folds.png)

## 12 / Recognition on unfamiliar people and signs

Counts of correct predictions · one seed · separate reference sets

Source — warp_study/summary.json. Both signer columns use 233 clips. Both sign columns use 239.

[SVG](figures/12_transfer.svg) · [PDF](figures/12_transfer.pdf) · [PNG](figures/12_transfer.png)

## 13 / How certain is the gain over earlier systems?

Cross minus comparator · five folds · 95% paired bootstrap intervals

Source — warp_study/cross.json. Each interval uses 2,000 paired resamples. Selection uncertainty is excluded.

[SVG](figures/13_uncertainty.svg) · [PDF](figures/13_uncertainty.pdf) · [PNG](figures/13_uncertainty.png)

## 14 / How local scores evolved

Combined scores · five-fold comparisons omit the legacy BiLSTM throughout

Source — review_1628/inventory.json, warp_study/summary.json and cross.json. Several changes separate stages.

[SVG](figures/14_history.svg) · [PDF](figures/14_history.pdf) · [PNG](figures/14_history.png)

## 15 / Blending the earlier networks

Combined local results · shares refer to Core and Retrained

Source — hold_study/scores.json. Core already includes retrained components.

[SVG](figures/15_blends.svg) · [PDF](figures/15_blends.pdf) · [PNG](figures/15_blends.png)

## 16 / Longer training had different effects by track

Local validation at fixed updates · earlier screening folds 0 and 1, seed 943

Source — deep_study/comparison.md. Adaptive translator and restoration recognizer. These are screening curves.

[SVG](figures/16_curves.svg) · [PDF](figures/16_curves.pdf) · [PNG](figures/16_curves.png)

## 17 / How Cross makes predictions

Two independent paths produce 50 sentences and 124 sign labels.

Source — hold_text.py, warp_predict.py and warp_cross.py, verified against submission files.

[SVG](figures/17_pipeline.svg) · [PDF](figures/17_pipeline.pdf) · [PNG](figures/17_pipeline.png)

## 18 / How a flexible alignment works

Illustrative sequences only. This example contains no measured sample.

Source — Schematic of the dynamic programming rule in the frame matcher.

[SVG](figures/18_dtw.svg) · [PDF](figures/18_dtw.pdf) · [PNG](figures/18_dtw.png)

