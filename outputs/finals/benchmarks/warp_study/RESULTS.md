# Training on trimmed clips · 19 December

**Try [submission_cross.csv](submission_cross.csv) first.** It keeps the previous 50 translations and uses the newly trained trim-only recognizer with dynamic time warping at prediction time. It changes eight recognition labels from Crop DTW and 47 from Crop Sync. This combination was proposed after inspecting the five-fold results and before the recognition replay and exclusion scores arrived. It is exploratory. No file was uploaded.

## What changed the decision

| System | Clean five-fold | Camera shift | Semifinal replay | Shifted replay |
|---|---:|---:|---:|---:|
| [Earlier Crop Sync](../hold_study/submission_crop_sync.csv) | 0.20030 | 0.19952 | 0.20127 | 0.20182 |
| [Earlier Crop DTW](../hold_study/submission_crop_dtw_only.csv) | 0.20050 | 0.19664 | 0.20943 | 0.20968 |
| [Trim training, Sync prediction](submission_trim_sync.csv) | 0.19999 | 0.19532 | 0.20494 | 0.18801 |
| [Trim training, DTW prediction](submission_trim_dtw.csv) | 0.20270 | 0.19607 | 0.21253 | 0.19901 |
| [DTW training, Sync prediction](submission_warp_sync.csv) | 0.19783 | 0.19494 | 0.19507 | 0.18395 |
| [DTW training and prediction](submission_warp_dtw.csv) | 0.19993 | 0.19302 | 0.19281 | 0.18556 |
| [Earlier translation, trim-trained DTW recognition](submission_cross.csv) | 0.20355 | 0.19940 | 0.20943 | 0.20614 |

All four columns use the supplied combined metric. The replay reuses earlier development data, and camera changes were simulated. The comparisons apply to these local conditions. The exploratory change from Crop DTW was +0.00305 on clean folds, with a 95% paired interval from −0.00070 to +0.00660. The shifted change was +0.00276 with an interval from −0.00155 to +0.00718. Neither comparison establishes a reliable advantage. Crop Sync remains marginally ahead on shifted folds and Crop DTW leads on shifted replay.

**Training with DTW.** Against trim-only training using the same DTW recognizer, the extra loss lowered the mean by 0.00277 clean and 0.00305 shifted. Both paired intervals include zero. This evidence concerns the tested contrastive objective and weight. DTW remained useful for matching isolated signs at prediction time.

**Translation.** The old blend scored 0.18793 clean and 0.18572 shifted. The trim-trained version reached 0.18623 and 0.17906, and DTW training reached 0.18487 and 0.17685. Across 281 clean held-out sentences these produced 8, 8 and 6 exact matches respectively. Among the 73 actually cropped sentences each had 21 predictions with no word overlap. Trim training did better on the strict signer check (0.05779 versus 0.05500) and original replay. [Translation details](T1_edges.json)

**Recognition.** Using DTW at inference, trim-only training improved the clean score from 0.21307 to 0.21917. Correct predictions rose from 114 to 117 of 409. Among the 22 regular validation clips actually shortened, the count fell from six to five. The gain came from the remaining clips, where accuracy went from 108 to 112 correct. Changing the reference gallery and training data can affect even queries that retain all their frames. The gain cannot be attributed to cutting off idle frames in a test clip. [Recognition details](T2_edges.json)

On excluded signers the corresponding clean recognition counts were 69, 73 and 71 of 233 for the earlier model, trim and DTW training. For sign classes excluded during fitting, the counts were 43, 45 and 43 of 239. These are single-seed component checks. Gallery coverage limits generalization to one-example signs.

## Records

We completed 38 translation and 46 recognition fits, totaling 120,300 optimizer updates. Of those, 15,028 included the DTW loss. All eight full-data checkpoints were reloaded to verify predictions. The three previous CSVs were reconstructed exactly, including the 20% DTW alternative. An initial scoring pass indexed past the labeled rows during test export. The corrected collector omits labels for test queries. No training or validation predictions changed. The original and resumed scoring logs are retained.

[Full comparison](comparison.md) · [Methods and reproduction](METHODS.md) · [Run ledger](events.jsonl) · [Training and export audit](audit.json) · [Exploratory comparison](cross.json) · [Tests](tests.log) · [Source snapshot](source/)
