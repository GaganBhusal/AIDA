# How Cross reached 0.20539

**Team 32 bit · AIDA 2026 · Nepali Sign Language finals · 19 December 2026**

Personal study notes for understanding the system and preparing for questions. The team can use the evidence and figures below to write the competition report in its own words.

## 01 / Start with the two decisions

Imagine receiving a silent recording described entirely by moving points. If the task asks for a **sentence**, we have to estimate where one unit of meaning ends, which words fit the movements, and what order makes sense. If the task asks for **one sign**, we can compare the movement with examples whose names we already know. Cross takes these two different routes.

![The two independent prediction paths](figures/17_pipeline.png)

**The short explanation to remember.** We corrected a large difference in how the landmark coordinates were oriented. For sentences, we kept the translator that had already worked well. For single signs, we retrained on clips with quiet edges removed and let the model match movements performed at different speeds. The final file combines the answers by task.

The 50 translation rows came from the earlier Crop DTW file. Their values also match Crop Sync. The 124 recognition rows came from the new trim-trained model using dynamic time warping (DTW) during prediction. I checked every row against these source files. Cross changed eight recognition labels from Crop DTW and 47 from Crop Sync.

**If you have ten minutes**, read sections 1, 3, 6, 10, 12 and 16. For the complete story, follow the sections in order. Figure numbers in the filenames stay fixed so that you can locate the underlying values even if you reorganize the guide.

## 02 / What the leaderboard established

The team reported **0.20539 on the public leaderboard**, first in the supplied snapshot. Team BOSC had 0.15091. The gap was 0.05448 points. Cross improved on our earlier public best of 0.05398 by 0.15141 points. The screenshot said approximately 30% of test rows determined the public score, leaving approximately 70% for the private standings. The final rank is unknown here.

![Selected finals submissions](figures/01_public.png)

The earliest runs reused the semifinal approach. We trained recognition first, then initialized the matching translation encoder with its weights. The translation system had an auxiliary alignment loss called CTC and a decoder that generated words one by one. Beam search kept several partial sentences alive instead of taking only the highest-scoring next word. Beam width three improved the first BiLSTM submission from 0.04192 to 0.04410.

| Earlier finals recipe | First public result | Later public result |
|---|---:|---:|
| BiLSTM | 0.04192 | 0.04410 with beam search, 0.01676 overnight |
| Transformer | 0.03225 | 0.03241 second attempt, 0.04044 overnight |
| Squeezeformer | 0.01684 | 0.01136 overnight |
| QuartzNet | 0.03526 | — |
| Region-aware ST-GCN | 0.02322 | — |
| Motion matcher with BiLSTM recipe | 0.05398 | 0.03675 with Squeezeformer translation |

A public result belongs to the submitted pair of tracks. It cannot tell us either task score in isolation. A different split, decoder or training schedule can also change the ranking. The semifinal had a different test set, so its scores belong in a separate comparison. The chart and table use results provided by the team. They cover the reported submissions and do not reconstruct unreported entries.

## 03 / What the data actually contains

The finals release contains 2,192 clips. A clip consists of frames of landmark coordinates saved in a compressed NumPy file. A **landmark** is a tracked location such as a wrist, fingertip or corner of the mouth. The models receive numbers describing movement. They do not read the original video pixels.

| Task | Labeled clips | Hidden clips | Required answer |
|---|---:|---:|---|
| Track 1, translation | 281 | 50 | A sentence in Nepali |
| Track 2, recognition | 1,737 | 124 | One label from 1,498 possibilities |

![Three data constraints](figures/02_support.png)

Three limitations shaped almost every experiment.

- **Different people sign differently.** One of the six translation signers supplied 193 of 281 sentences. The other five contributed 40, 24, 22, 1 and 1. A shuffled validation fold often contains people already seen in training.
- **Most signs have only one recorded example.** Exactly 1,328 labels have a single clip. The 170 repeated labels account for the remaining 409 clips. This makes learning by reference matching attractive. It also limits what regular validation can measure.
- **The dictionary and the sentence vocabulary only partially overlap.** Just 182 of 697 distinct sentence words have exact isolated-label matches. Only 12 of 281 sentences are fully covered by that dictionary. Across the five sentence folds, 555 of 1,265 held-out word occurrences were missing from the corresponding training sentences. Adding isolated signs still left 423 outside the decoder vocabulary.

This explains why filtering the dictionary to shared words was worth testing and why deleting all unmatched words from the target sentences would have discarded valuable supervision.

## 04 / How the competition score works

The official scoring file gives each task **half** of the total weight. The 50 translation rows therefore matter as much as the 124 recognition rows. A 0.01 improvement in either task adds 0.005 to the combined score if the other task stays fixed.

| Component | Weight within its task | What it rewards | Cross clean fold mean |
|---|---:|---|---:|
| BLEU-4 | 40% of T1 | Matching word sequences up to four words, with a brevity penalty | 0.03135 |
| ROUGE-L | 30% of T1 | Shared words in the right relative order, allowing gaps | 0.29737 |
| chrF++ | 30% of T1 | Overlapping character and word sequences | 0.28726 |
| Accuracy | 40% of T2 | Fraction of correct sign predictions | 0.28609 |
| Macro F1 | 60% of T2 | Average label-wise balance of precision and recall | 0.17456 |

We ran the official scorer on saved predictions for each fold and then averaged the resulting scores. Translation reached **0.18793**, recognition **0.21917**, and their equal-weight mean was **0.20355**. These are internal estimates. The public result is one combined number, 0.20539. It does not mean that 20.539% of the sentences were translated correctly.

BLEU-4 is particularly fragile here. In the former semifinal replay, Cross had zero BLEU-4, but ROUGE-L was 0.32474 and chrF++ was 0.27172. A prediction can contain useful words yet fail to reproduce four consecutive words. Those other measures brought the translation score to 0.17894.

## 05 / How we made the comparisons fair

**Five-fold validation.** Split the labeled data into five parts. Train on four and predict the fifth. Repeat until each eligible example has one prediction from a model that did not train on it. This is what an out-of-fold prediction means. Translation covers all 281 sentences. Recognition rotates the 409 repeated-label clips and keeps singleton labels available as competing references. A training fold cannot use the query itself as its own reference.

![Per-fold Cross results](figures/11_folds.png)

**Why report several checks?** They ask different questions.

| Check | What changes | What it tells us |
|---|---|---|
| Folds 0 and 1 | Used to screen many ideas | Which ideas deserved more runs |
| Folds 2–4 | Later checks on other clips | Whether the earlier pattern continued |
| Replay | Withhold the former semifinal test, 50 sentences and 123 signs now labeled | How the recipe transfers to a historical split |
| Camera stress | Transform only held-out queries, retaining training references | Sensitivity to orientation, scale, position and noise |
| Signer exclusion | Remove a person from training, including their auxiliary dictionary clips for strict T1 | How the model copes with a new signer and less training data |
| Class exclusion | Hide the target sign class during fitting, then supply one labeled reference | Whether the representation transfers to new labels |

The folds are reused across studies. Replay overlaps them. The team examined both during development. Treat them as diagnostic evidence. The private leaderboard is still unseen. The variation from 0.17706 to 0.21908 across clean folds is a useful reminder of the influence of sample choice.

## 06 / The coordinate problem

Two trackers report the same wrist. The hand tracker locates it as the base of the fingers. The pose tracker locates it as the end of the forearm. Their depth coordinates can have different origins, but the projected wrist positions should usually be close.

We measured their distance in the first two coordinates and divided by the clip’s median shoulder width. We counted visible pairs farther apart than 0.35 shoulder widths. This gives a check that can be run without knowing the sign.

![Wrist disagreement before and after alignment](figures/06_wrist.png)

| Source | Pairs exceeding the threshold | After alignment |
|---|---:|---:|
| Translation training | 550 of 71,568 | 550 |
| Translation test | 12,258 of 12,281 | 156 |
| Recognition training | 1,028 of 243,157 | 1,028 |
| Recognition test | 17,374 of 17,417 | 28 |

**What the correction does.** For each clip independently, we estimate the depth direction using the typical direction between corresponding wrist detections. Where motion is sufficient, we also fit a plane through the hand trajectories and check that it supports the estimate. The shoulder and eye lines help define horizontal. Projecting all landmarks into that frame brings the body and hands back into a consistent orientation. Unreliable estimates use fallback axes.

This pattern is consistent with a coordinate-frame shift. We do not know how it arose. The transform itself uses wrists, so improved wrist agreement is partly expected. To check whether this mattered for prediction, we deliberately changed held-out clips with known answers.

![Camera-change experiment](figures/07_alignment.png)

The earlier density system fell from 0.20029 to 0.06884 after simulated changes. Aligning those same clips before prediction restored 0.19543. Blending in retrained models reached 0.19938. That is strong evidence for recovery under the tested conditions. The entire public increase from 0.05398 to 0.20539 involved many simultaneous changes and cannot be credited to alignment alone.

## 07 / From 543 points to usable movement

**First select the anatomy.** The raw layout contains 468 face points, 42 hand points and 33 body points. We retained a standard 80-point subset. This removes 463 raw locations, including knees, ankles and feet.

| Kept region | Points | Purpose |
|---|---:|---|
| Left and right hands | 42 | Finger configuration, wrist location and movement |
| Lip contour | 20 | Mouth movement for translation |
| Eyes, eyebrows and nose | 10 | Facial anchors, including a reference for relative position |
| Shoulders, elbows, wrists and hips | 8 | Upper-body coordinates, arm position and scale |

The subset is a shared preprocessing layout. Each model uses selected derived features. For example, the final recognition network receives 288 channels and excludes the 40 explicit mouth-motion channels used by translation. Four extra face points and pose confidence were used for diagnostics. They are outside the main 80-point input.

**Then normalize each clip.** We mark missing detections, fill gaps where observations exist, and keep permanently absent regions zero. We subtract the midpoint between the shoulders and divide by median shoulder span. We center depth separately for hands, face and pose. A wrist-relative hand representation describes finger shape, while a separate body-relative path retains where the hand was moving. Light temporal smoothing reduces frame-to-frame jitter.

**Finally put each clip on a common time grid.** Translation uses 96 steps of 328 features. Recognition uses 48 steps of 288 features. Features include finger directions, joint bending, fingertip separation, wrist position and visibility. We build a uniformly spaced view and another that assigns more samples to movement. Training can interpolate between them. The final DTW frame matcher uses the uniform view of the cropped sequence.

## 08 / Were still frames a problem?

The first crop already removed frames outside the interval between the first and last visible hand when there were enough detections. The remaining question was whether someone could hold their hands still while the trackers continued to see them.

![Effect of edge trimming](figures/08_edges.png)

The additional rule checks smoothed wrist and fingertip motion relative to the shoulders. At least six quiet frames at an edge qualify. We preserve three context frames, remove at most 20% per end, skip very short or nearly static clips and leave pauses in the middle intact. A held pose can carry meaning. The rule estimates low movement, not linguistic boundaries.

Extra trimming affected 73 of 281 training sentences and 18 of 50 test sentences. In recognition it affected 289 of 1,737 training clips and 10 of 124 test clips. The older visibility crop had already removed 17.65% of recognition test frames. The extra crop removed 0.69% of what remained. Those percentages use different denominators.

Among the 409 regular recognition queries, only 22 received the extra cut. Crop DTW got six of those right and the new trim-trained system got five. On the other 387 queries the count rose from 108 to 112. Training and reference preparation changed too. Simply removing idle frames from a test query cannot explain the improvement.

## 09 / What we tried before Cross

The first five architectures offered different ways to read movement. **BiLSTM** reads the sequence in both directions. **Transformer** lets frames attend to other frames. **Squeezeformer** mixes temporal convolution and attention with a compressed sequence. **QuartzNet** uses lightweight time convolutions. **Region-aware ST-GCN** treats connected body regions and their movement as a graph. The early workflow trained Track 2 first and transferred matching encoder weights to Track 1.

We then tried bidirectional GRUs, dilated temporal convolutions, convolution with attention, regional hand and body encoders, phrase retrieval, learned sign comparisons and networks that compare ordered pairs of movements. They appear in the history because they informed the design. Cross uses separate specialized networks for its two tasks.

![Selected local milestones](figures/14_history.png)

In this plot the legacy BiLSTM is omitted consistently because it had compatible recognition checkpoints only for folds 0 and 1 and replay. For example, the regional model with TCN and the full dual system scored 0.26375 on the first two recognition folds. That is a single-task screening number. The five-fold result for the comparable regional system without BiLSTM was 0.19340. Comparing 0.26375 directly against the two-task Cross result would mix both the metric and the split.

The earliest recognition-only tests are also informative. On the former semifinal replay, a BiLSTM scored 0.09556, motion matching 0.13003 and one early fusion 0.08978. Combining two plausible signals can make a system worse. A later few-shot trial scored 0.12361 and 0.17905 on folds 0 and 1, and 0.13518 on replay.

## 10 / What augmentation taught us

Augmentation means changing an example in a way that should preserve its meaning. During the BiLSTM comparison we created four saved variants per training clip with smooth speed changes and small rotations. Every validation clip stayed untouched. We compared this with random augmentation generated during training.

![Live and saved augmentation](figures/03_augmentation.png)

The mean fell from 0.15842 to 0.13706, a loss of 0.02136. Both folds declined. This result applies to that fixed bank of four variants. It does not establish that every form of offline augmentation fails.

Later runs mixed different time grids, warped time smoothly, masked short intervals, dropped feature channels and introduced camera perturbations. Training and evaluation used separate random streams. For recognition we trained with a second simulated and realigned view of each clip. Stronger smoothing and a face-relative input alternative were screened too. Plain alignment won the early translation comparison. Alignment with view variation won recognition.

![Learning curves](figures/16_curves.png)

These are validation scores at fixed optimizer updates for earlier models. Translation was already nearly flat late in this run. Recognition still improved. We kept fixed schedules for the controlled comparison. A decreasing loss on training batches alone cannot tell us whether a network generalizes.


## 11 / Track 1 learned to build sentences

**Retrieval** means choosing an entire sentence from training. This works surprisingly well when phrases repeat. It also forces us to copy any wrong words in the chosen sentence. **Generation** lets us assemble a sentence nobody signed in exactly that form in training. That flexibility comes with a harder problem. The clips have sentence labels and no word timestamps.

![Translation experiments on folds and replay](figures/04_translation.png)

The scratch GRU scored 0.09915. Retrieving a phrase reached 0.14225. Combining evidence about which phrase fits reached 0.15605. Restricting dictionary assistance to shared vocabulary in a ranking experiment reached 0.16184. These were useful stepping stones. We did not delete the remaining words from real translations.

**Why move on from retrieval?** The Switch recipe scored 0.16704 on regular folds, ahead of Ordered at 0.15572. Ordered did better on replay (0.16499 versus 0.15676) and when withholding people from sentence training (0.07189 versus 0.05594). It also produced 49 sentences absent from training among 50 test predictions. Novelty shows flexibility. It says nothing by itself about correctness.

| Training material for one generation experiment | Five-fold T1 |
|---|---:|
| Real sentences | 0.13333 |
| With isolated dictionary training | 0.13514 |
| With synthetic sequences | 0.13770 |
| Combined recipe | 0.14979 |

**The strongest measured change** came from learning how fast the sentence progresses and searching over its length. The two-seed adaptive system reached 0.18261. Adding length search reached 0.18936 and improved replay from 0.16932 to 0.17728. Cross gives up 0.00143 on clean folds versus that earlier search and reaches 0.17894 on replay. Its appeal was the balance across conditions.

A character decoder could theoretically spell unfamiliar words. In the two-fold check it scored 0.10019 against 0.16265 for the word model. It recovered none of the 234 out-of-vocabulary occurrences. A larger output space alone did not solve the missing training evidence.

## 12 / Follow one sentence through Cross

Imagine a three-part movement meaning “I drink water.” This English illustration is invented to show the algorithm. The real output is Nepali. There is no assumption that each sign corresponds exactly to one spoken word.

1. **Encode the movement.** Start from 96 time steps with 328 numbers each. The same hand encoder processes each hand. Short temporal filters detect local changes. A bidirectional GRU with 96 hidden units per direction lets a frame use earlier and later context. This is an offline system that can see the full clip.
2. **Learn a clock.** At each step the model predicts a positive advance. The cumulative advances describe progress through the sentence. An extended hold can take many frames while advancing little. Attention pools nearby frames into each candidate word position. Training rewards correct words and penalizes timing errors where supervision is available.
3. **Teach timing without manual timestamps.** The adaptive training batch uses 32 real sentence draws and 16 artificial sequences built from two to seven isolated signs. Their joins give approximate boundaries for supervision. Artificial joins cannot fully reproduce the way a signer flows between signs.
4. **Ask how many words fit.** An ensemble of 240 randomized decision trees estimates plausible lengths. A regularized linear model gives another estimate. The decoder considers 2 through 11 words. It combines the length prior, confidence in the proposed words and distance from the linear estimate. It never reads the target length at test time.
5. **Combine four predictions.** Two seeds, 943 and 287, supply an earlier aligned view and two supply the pose-retrained view with motion cropping. The earlier branch carries 25% and the cropped branch 75%. Both translators were trained before the extra motion crop was introduced. For each length and position, each model supplies up to 12 candidate words. Their probability votes are joined by word.
6. **Choose the sentence.** A dynamic program keeps the best route to each possible next word. For example, “drink” might narrowly lose in isolation yet win when followed by “water.” Adjacent word counts from training supply a modest bonus, capped at three observations. An immediate repeat costs three score units. This rewards familiar transitions and can also suppress a legitimate repetition.

For the technical discussion, the transition bonus is 0.55 × log(1 + min(3, count)). The decoder adds it to log word scores. This last step is a Viterbi-style path search. We tested beam search on the early BiLSTM. The two decoding methods belong to different generations of the project.

## 13 / Track 2 learned to compare movements

With 1,328 singleton labels, training a separate decision boundary for each class leaves very little evidence for most classes. Instead, a shared network learns a representation in which related movements are close. At prediction time a labeled collection of reference clips supplies the possible answers. We call that collection the **gallery**.

![Recognition methods](figures/05_recognition.png)

The early temporal CNN and bidirectional GRU reached about 0.15. Combining temporal features with attention reached 0.16858. Verifiers learned to judge whether a query and reference match. Regional features and verifiers reached 0.19340. Ordered pairs represented which movement came before another. The density approach also accounted for references that match many unrelated queries. Those experiments reached 0.20435 and 0.21122.

**What the final recognizer learns.** It processes 48 steps of 288 features. Shared hand features and upper-body information feed residual temporal filters with spacing 1, 2 and 4. The training network can summarize the whole clip, halves, quarters and the 15 ordered pairs of six segments. This teaches both shape and order.

Training samples 96 labels at a time. Where possible, two different clips demonstrate the same sign. Where only one exists, two augmented views supply a positive pair. Other signs and stored examples provide negatives. An auxiliary task learns to recover masked hand information. Two views of one performance still lack the diversity of two real people.

**What survives at inference.** Cross uses the local frame representations of the two trim-trained recognition networks. The final decision uses neither a vote across the original five architectures nor the earlier density ensemble. Each seed compares the query to the full labeled gallery, including singleton alternatives.

## 14 / Why DTW helps during prediction

A slow signer may reach a raised-hand pose halfway through a clip. A fast signer might reach it after one quarter. Comparing frame 12 to frame 12 can penalize the right sign. Dynamic time warping lets one sequence advance while the other waits. It preserves order.

![Illustration of fixed timing and flexible alignment](figures/18_dtw.png)

**The exact recognition recipe** starts with the uniform time grid. Pool 48 hidden states into 16 local vectors, each with 128 values, and normalize them. Compute all pairwise costs as one minus cosine similarity. A dynamic program finds the cheapest forward path within four positions of the diagonal. A diagonal step counts twice and we divide total cost by 32. The band limits extreme stretches.

For each label keep its closest reference. For each seed scale the scores using the gap between the best and tenth-ranked alternatives. Average the two sets of normalized scores and choose the highest-scoring label. No track 1 words are consulted.

![Direct matcher comparison](figures/09_timing.png)

With identical motion-cropped queries in the earlier study, fixed matching gave 0.18428 and DTW gave 0.21307 on clean folds. Under camera perturbation the corresponding scores were 0.18453 and 0.20757. Even without extra motion cropping, DTW improved the clean result from 0.18031 to 0.20913. Flexible timing helped more here than the extra crop. These are direct matcher comparisons. The stronger Crop Sync ensemble below also uses other signals.

## 15 / Which blends made sense?

**Core** already included earlier and retrained components. **Retrained** placed more emphasis on networks trained for corrected coordinates. The two parents therefore share information. Combining them changes how much the same evidence counts. For translation we combined candidate probabilities before choosing words. For recognition we combined numeric scores before choosing a label.

![Blend weights and generalization](figures/15_blends.png)

A 75% Core and 25% Retrained mix scored 0.20049 on clean folds versus 0.19930 and 0.19537 for its parents. On replay it scored 0.18483, behind Retrained at 0.19108. Moving toward Retrained helped replay but cost clean performance. There was no universally best blend.

| Name in the logs | How recognition was decided |
|---|---|
| Crop Sync | 40% Core, 40% cropped retrained scores and 20% fixed-time frame scores |
| Crop hybrid | Same first 80%, with DTW replacing the last 20% |
| Crop DTW | Only DTW scores from the earlier recognition networks |
| Trim DTW | DTW scores from networks trained with the extra motion crop, with a trimmed gallery |
| Cross | Trim DTW recognition paired with the earlier Crop DTW translation outputs |

Crop Sync and Crop DTW share identical sentence outputs. The clean combined difference between them was only 0.00020. The larger gain in the direct matcher study compared two isolated methods. A strong ensemble already recovers much of that benefit.

## 16 / The final controlled comparison

The latest study ran 38 translation fits and 46 recognition fits. Each translation fit used 1,350 optimizer updates and each recognition fit used 1,500. Together that is 120,300 updates. An update is one parameter change from one batch. An epoch is a pass through the dataset. Small networks, cached features and concurrent jobs help explain how we ran many fits.

**Trim** extended the motion crop to training clips, synthetic source signs, recognition training views and the reference gallery. **Warp** added a training objective to Trim. Every fourth step it compared six-part representations of paired examples with DTW. It chose the cheapest of 571 allowed paths within one interval of the diagonal. It encouraged matching pairs to be closer than other pairs. The extra loss had weight 0.4 and temperature 0.08. It ran on 15,028 updates across the study.

![Seven finalists on four local conditions](figures/10_finalists.png)

| Combined system | Clean | Shifted | Replay | Shifted replay |
|---|---:|---:|---:|---:|
| Crop Sync | 0.20030 | **0.19952** | 0.20127 | 0.20182 |
| Crop DTW | 0.20050 | 0.19664 | 0.20943 | **0.20968** |
| Trim Sync | 0.19999 | 0.19532 | 0.20494 | 0.18801 |
| Trim DTW | 0.20270 | 0.19607 | **0.21253** | 0.19901 |
| Warp Sync | 0.19783 | 0.19494 | 0.19507 | 0.18395 |
| Warp DTW | 0.19993 | 0.19302 | 0.19281 | 0.18556 |
| Cross | **0.20355** | 0.19940 | 0.20943 | 0.20614 |

**Why Cross?** Earlier translation scored 0.18793 clean and 0.18572 shifted. Trim translation gave 0.18623 and 0.17906. For recognition the direction reversed. Trim DTW reached 0.21917 clean against 0.21307 for Crop DTW. We kept the stronger component for each task on those checks. That choice followed inspection of the folds, so the result is exploratory.

Adding the DTW loss lowered the combined mean by 0.00277 clean and 0.00305 shifted versus Trim with the same prediction method. Both intervals include zero. Our evidence favors DTW as a comparison rule at inference. We have no demonstrated gain from this particular training objective.

## 17 / Where Cross still fails

**Translation.** Out of 281 held-out sentences, eight matched the reference exactly and 70 had no word in common with it. Of the 73 sentences where extra cropping occurred, 21 had zero overlap under each of the three training recipes. A meaningful partial translation can score above zero. The model still misses a great deal of the content.

The strict signer check removed the held-out person from both the real sentence data and auxiliary isolated examples. The earlier translation component scored 0.05500 clean and 0.05558 shifted. Trim training reached 0.05779 clean. This is a harder protocol than removing someone from the sentence set alone. It also cuts training volume sharply when the dominant signer is removed.

![Recognition with signer and label exclusions](figures/12_transfer.png)

**Recognition.** With new signers the earlier DTW component got 69 of 233 correct, Trim got 73 and Warp got 71. With classes hidden during fitting and one reference supplied afterward the counts were 43, 45 and 43 of 239. These are counts from single-seed checks. They do not measure the full submission or a system with no example at all.

**A useful error audit.** Relative to Crop DTW, Cross changed 34 of 409 regular validation labels. Four errors became correct and one correct answer became wrong. The other 29 changes replaced one wrong answer with another. The net change was three more correct signs, from 114 to 117. On the 124 hidden recognition queries there were eight changes. Without target labels we cannot say which changes helped there.

## 18 / What we can defend statistically

![Paired uncertainty intervals for Cross](figures/13_uncertainty.png)

For each comparison, take the same held-out examples for both methods, sample them with replacement within folds, recompute the score difference and repeat 2,000 times. A 95% interval that crosses zero means these data are compatible with either direction of change. The procedure describes variation across clips with the fitted models held fixed.

| Comparison on matched folds | Mean change | 95% paired interval |
|---|---:|---:|
| Density versus Ordered, clean | +0.02025 | +0.00822 to +0.03001 |
| Cross versus Crop DTW, clean | +0.00305 | −0.00070 to +0.00660 |
| Cross versus Crop DTW, shifted | +0.00276 | −0.00155 to +0.00718 |

**Where the earlier improvement came from.** Ordered to Density raised translation from 0.15572 to 0.18936 and recognition from 0.20435 to 0.21122. At equal weights, translation contributed about 0.01682 of the 0.02025 combined gain, roughly 83%. The change persisted on folds 2–4, where the combined mean went from 0.17127 to 0.19123. The matched five-fold comparison omits an older BiLSTM that lacked checkpoints on every fold.

**What is less certain.** Cross was competitive across all four conditions. Its small lead over Crop DTW could disappear with another sample. These intervals omit retraining, signer sampling and the effect of choosing among many experiments. Even the very similar public and five-fold numbers cannot establish that the hidden 70% behaves the same way.

## 19 / Questions to practise aloud

**What was the most important discovery?** The coordinate systems appeared inconsistent. Two independent wrist estimates were far apart in almost every visible pair on hidden clips. A per-clip rotation reduced that discrepancy. A labeled simulation showed a large recovery in prediction quality after alignment. We cannot assign the whole public jump to a single fix.

**Did we use test answers to correct the camera?** The transform estimates axes from the clip’s own landmarks. We inspected unlabeled test geometry to diagnose the issue. The evidence for score recovery comes from simulated changes on labeled validation clips. We did see public scores while developing the system.

**Why did we stop transferring the recognition encoder?** A single sign needs a distinctive identity. Translation also needs timing and context. The final translator has its own parameters and still benefits from isolated examples in synthetic sequences. Several changes accompanied that switch, so sharing weights was never proved universally harmful.

**Did we remove legs or faces?** Knees, ankles and feet were removed. Hips remained. The translator uses lip motion, and face landmarks also help establish geometry. The recognizer omits the translator’s explicit lip channels.

**Is this a real-time interpreter?** No. The bidirectional encoder, length search and full-clip alignment can use future frames. A streaming system would need separate latency and quality tests.

**Did training with DTW win?** The final recognizer uses DTW at prediction time. Adding the training penalty slightly lowered the matched means. We kept the crop-trained recognizer without that loss.

**Why can 117 correct signs yield 0.21917?** The recognition metric gives accuracy 40% and macro F1 60%. An unbalanced set of errors can hurt macro F1. We score each fold separately and average. A pooled fraction alone answers a different question.

**What would you show a judge first?** Show the wrist plot and the simulated camera comparison together. Follow with length search for translation and fixed versus flexible matching for recognition. Finish with the strict signer results. This explains both the gains and the remaining risks.

## 20 / Evidence and reading map

**How to use the package.** The HTML edition includes expandable experiment tables. The editable Markdown uses relative image paths. Keep it beside the figures folder. The figure index identifies the source of each comparison. Use SVG for editable diagrams, vector PDF for typesetting and PNG for pasting into a document. The DTW illustration is schematic. The leaderboard figure uses the results supplied by the team.

| Question | Where to look in the local repository |
|---|---|
| What scoring formula ran? | outputs/finals/data/final-public/metric.py and the study guide’s audit.py |
| What was kept and aligned? | scripts/pose_raw.py, pose_views.py and warp_data.py |
| How were words trained and selected? | scripts/deep_text.py, deep_decode.py, hold_text.py and transfer_paths.py |
| How did we compare signs? | scripts/deep_rec.py, hold_frames.py and warp_predict.py |
| What changed during training? | scripts/warp_train.py and benchmarks/warp_study/METHODS.md under outputs/finals |
| How was the file assembled? | scripts/warp_cross.py and outputs/finals/benchmarks/warp_study/cross.json |

The study guide rechecked the final file hash, the origin of all 174 rows and the official scores from saved fold and replay predictions. The last training study also reloaded eight full-data checkpoints. Its test suite recorded 69 passes and 24 warnings. An export indexing error in that study was corrected in the scoring pass. The correction skipped labels for test rows and left validation predictions unchanged.

**Research ideas recorded in our experiment notes.** These papers explain design motivations. All numerical results in this guide come from the team’s own runs or reported Kaggle submissions.

- [Kim et al. on keypoint-based translation](https://arxiv.org/abs/2204.10511) and [Roh et al. on landmark anchors](https://www.sign-lang.uni-hamburg.de/lrec/pub/24052.html) give background on representing hands relative to the body.
- [Zhang et al. on viewpoint adaptation](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhang_View_Adaptive_Recurrent_ICCV_2017_paper.pdf) motivated the viewpoint experiments. Our correction estimates the frame from geometry.
- [SAGE](https://arxiv.org/abs/2507.09266) informed our interest in temporal segments. [Speech translation with concatenation](https://aclanthology.org/2021.iwslt-1.33/) suggested testing synthetic sequences.
- [Mask-Predict](https://aclanthology.org/D19-1633/) motivated considering several output lengths. [Luong and Manning](https://aclanthology.org/P16-1100/) informed the rare-word spelling experiment.

**Before citing any score**, name the task, split, input condition and metric. For example, “Cross achieved a mean combined score of 0.20355 on five internal folds and 0.20539 on the public leaderboard.” Report the two observations separately.
