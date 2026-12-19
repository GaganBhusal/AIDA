# AIDA finals | From landmarks to Cross

## 01 / What changed our results?

**Cross is a task-level combination.** Track 1 uses four segment-based translation checkpoints, two predictors of sentence length and a word-sequence decoder. Track 2 uses two temporal encoders and a reference gallery. It compares local embeddings with dynamic time warping (DTW). There is no common checkpoint between the two tasks in Cross. The early BiLSTM submissions did transfer weights between tasks.

| Decision | Comparison with other factors held as close as possible | Finding |
|---|---|---|
| Correct the coordinate frame | Earlier combined system, same simulated shift, before vs after alignment | 0.06884 → 0.19543. Largest recovery under shift. |
| Change the sentence model | Ordered → adaptive direct, five-fold T1 | 0.15572 → 0.18261. Improved every fold. Several training changes are bundled. |
| Search lengths | Same adaptive outputs, direct → search | 0.18261 → 0.18936. Helpful mean, uncertain advantage. |
| Align sign sequences at inference | Exact same trim-trained T2 embeddings, fixed → DTW | 0.18884 → 0.21917. Improved every fold. |
| Train with DTW too | Trim DTW → Warp DTW, combined | 0.20270 → 0.19993. No demonstrated benefit. |
| Select each track separately | Crop DTW → Cross, combined | 0.20050 → 0.20355. Three additional correct signs. |

![Cross by task](../figures/17_pipeline.png)

**The public jump and the last experiment are different comparisons.** Team 32 bit reported 0.05398 for the earlier motion submission and 0.20539 for Cross. The public difference of 0.15141 spans several studies. We have no public counterfactual in which we changed only the camera transform, decoder or architecture. The latest local change was only +0.00305.

The report traces each feature and model decision back to its experiment. The HTML edition contains searchable original tables, including losing variants. Sections 16 and 21 explain the decisions without publishing example records. Section 26 distinguishes improvements supported by paired checks from small development-set wins.

## 02 / What is inside each file?

One row identifies a sequence. Training adds a signer ID, a relative path and either a Nepali phrase or a sign label. The test manifest specifies the task and sequence to answer. Signer IDs support split construction and diagnostics. They are not features in Cross. The input has already been converted to landmarks. We did not train a video detector.

| Array in one NPZ | Shape | What we use |
|---|---|---|
| face | T × 468 × 3 | x, y, z for selected lip and face locations |
| left_hand and right_hand | Each T × 21 × 3 | One wrist plus four joints per finger |
| pose | T × 33 × 4 | First three coordinates. Selected fourth-channel confidences are retained for diagnostics. |

T varies by recording. In the raw cache, the code concatenates face, left hand, pose and right hand, giving 543 xyz positions. It detects missing regions **before** rotation. When an entire region is zero for a frame, all xyz values of that region become NaN. Individual zero coordinates can be valid. A missing wrist treated as a real origin would induce a large artificial jump.

| Population | Count and content | Implication for fitting |
|---|---|---|
| T1 train | 281 clips, 1,265 tokens, 697 distinct word forms, 6 signers | Only 4.50 words per sentence on average. Median 4, range 2–11. |
| T1 test | 50 clips | One predicted sentence per clip |
| T2 train | 1,737 clips, 1,498 labels, 10 signers | 1,328 labels have one example, 109 have two, 53 have three and 8 have four. |
| T2 test | 124 clips | One valid dictionary label per clip |

T1 signer counts were 193, 40, 24, 22, 1 and 1. T2 counts were 636, 457, 395, 149, 43, 27, 21, 4, 3 and 2. The three most frequent T2 signers contributed 1,488 of 1,737 clips. A shuffled evaluation heavily rewards performance on those distributions.

Source · train_t1.csv, train_t2.csv, test.csv, pose_raw.py, landmarks_spec.py and the sign index map.

## 03 / What the data ruled out

![Label coverage](../figures/02_support.png)

**The dictionary cannot specify the sentence targets.** We normalized Unicode to NFC and collapsed whitespace. Exact matching keeps inflections and spelling differences distinct. Only 182 of the 697 sentence types exactly match a T2 label. That gives 201 eligible isolated clips if the bank is restricted to shared words. Allowing contiguous phrases of up to four words adds one more clip. Exact string coverage is narrower than semantic coverage.

Filtering the other way would delete 784 of the 1,265 target tokens, empty 37 sentences and leave only 12 complete. We kept the main targets intact. The shared vocabulary experiment restricted auxiliary pretraining or alignment, never the required answer.

**The decoder has a hard ceiling.** Across the held-out folds, 555 reference tokens were absent from their sentence-training partitions. Including eligible isolated sign labels reduced that count to 423. A whole-word output layer cannot emit a word outside its fitted vocabulary. Section 16 shows a specific example.

**A one-shot label is not a negative example.** If its only recording is held out, the system has no positive reference for that name. We therefore distinguish ordinary recognition validation, an unseen-class diagnostic with one reference restored and true zero-shot classification. We tested the first two.

Source · stream_lab/RESULTS.md, deep_study/RESULTS.md and the fold vocabularies.

## 04 / Which scores can be compared?

**Competition metric.** Compute each task separately. T1 = 0.40 corpus BLEU-4 + 0.30 mean ROUGE-L + 0.30 mean chrF++. T2 = 0.40 accuracy + 0.60 macro F1. Overall = (T1 + T2) / 2. Macro F1 averages over the union of predicted and reference labels. Predicting an unrelated label can add a zero-F1 class. BLEU is corpus-level, so pooling examples and averaging per-fold scores need not agree.

| Protocol | Training and evaluation boundary | What it tests |
|---|---|---|
| Screen | F0–1, often one seed. Some early checkpoints selected by best epoch. | Fast selection. Optimistic if quoted alone. |
| Five folds | T1 shuffled, 57/56/56/56/56 clips. T2 rotates the 409 repeated-label clips. Singletons remain candidates. | Mean of five separately scored folds. Each query excluded from its own fit and gallery. |
| F2–4 | Later three folds | Transfer beyond the initial screen. Reused during later work. |
| Replay | Former semifinal split, 50 sentences and 123 isolated signs. Recreate earlier training availability. | Historical partition, overlapping regular folds. |
| Stress | Same test questions with a simulated change to camera coordinates and noise | Sensitivity to the intervention. Clean training references stay fixed. |
| Strict signer | Exclude the person from T1 sentences and auxiliary signs. T2 retains supported classes. | New signer plus a smaller training set. |
| Novel class | Exclude classes from fitting and normalization. Add one reference per class afterward. | Generalization of the learned distance to unfamiliar labels. |
| Public | Kaggle combined score reported by the team | Roughly 30% of hidden rows. No per-task breakdown. |

The matching early BiLSTM was unavailable for F2–4. Some older “complete” rows therefore only exist on F0–1 and replay. We omit it across all five folds for matched historical comparisons. The original Ordered study also reported a mixed-availability mean of 0.18336. The consistent comparison baseline is 0.18004. They answer different questions.

## 05 / What was different about the hidden clips?

The geometry audit used landmark coordinates without hidden target labels. The central observation was anatomical redundancy. Both a hand landmark and a pose landmark measure the wrist. Different depth origins are expected. A large disagreement in the projected image plane is suspicious.

| After visibility crop | Frame count P10 / median / P90 | Median shoulder angle | At least one wrist absent throughout | Median no-hand frame fraction |
|---|---|---|---|---|
| T1 train | 74 / 141 / 254 | +1.05° | 15 / 281 | 0.94% |
| T1 test | 84.5 / 140.5 / 242.9 | −8.68° | 2 / 50 | 1.31% |
| T2 train | 51 / 77 / 210.4 | +1.35° | 615 / 1,737 | 1.23% |
| T2 test | 46 / 87 / 265.7 | −3.83° | 81 / 124 | 5.86% |

The last two columns measure different failures. A signer may use one hand for the whole clip while the other wrist is never tracked. That clip may have zero no-hand frames. The data alone cannot tell intentional one-handed signing from a detector failure. The right wrist was completely absent in only two T2 train clips and one T2 test clip.

For each simultaneously visible pair, compute the xy wrist distance divided by the median projected shoulder width. Flag values above 0.35. We use the paired geometry report for before/after counts. The separate population audit computes its denominator after the visibility crop, so its raw counts differ slightly.

| Population | Flagged before | Flagged after | Median gap, shoulder widths |
|---|---|---|---|
| T1 train | 550 / 71,568 | 550 | 0.064 → 0.064 |
| T1 test | 12,258 / 12,281 | 156 | 2.221 → 0.063 |
| T2 train | 1,028 / 243,157 | 1,028 | 0.064 → 0.064 |
| T2 test | 17,374 / 17,417 | 28 | 2.036 → 0.065 |

**Failure to avoid.** A large disagreement rate is neither a label error rate nor a missing-hand rate. Its denominator counts paired observations across time, not distinct people or clips. Long sequences have more influence on the flagged fraction.

Source · pose_study/population.json, T1_geometry.json, T2_geometry.json. The observed pattern supports coordinate shift. Its origin remains unknown.

## 06 / Alignment before normalization

**Why shoulder centering was insufficient.** If depth differences between hand and pose have been rotated into x or y, translating both wrists by the same shoulder center leaves their difference unchanged. Dividing by shoulder width only rescales it. We need to change the basis first. The transform is estimated independently for each clip.

**1. Estimate the depth direction.** Match corresponding hand and pose wrists. Retain finite paired 3D differences longer than 0.25 input units. Normalize each difference and take the componentwise median, then normalize again. Orient toward positive z. Fewer than four usable differences, almost zero measured hand depth or an implausible z component below 0.5 trigger the original depth-axis fallback.

**2. Check against motion geometry.** Fit a plane to centered wrist locations by SVD. A nearly stationary or straight trajectory gives an unreliable plane. Use the smallest-singular-vector normal only if the second singular value exceeds four times the third and normal · depth exceeds 0.985. In that case normalize 0.55 × wrist estimate + 0.45 × normal.

**3. Resolve rotation in the image plane.** Project median shoulder and eye directions onto the plane perpendicular to depth. Normalize their 75/25 weighted sum to obtain the horizontal axis. Use a cross product for vertical and an orthogonal fallback for a degenerate horizontal estimate. Right-multiply all xyz points by the same three-axis matrix. Missing observations remain missing.

**4. Check transfer separately.** A lower wrist error partly follows from the construction. To test usefulness, perturb held-out clips and score actual predictions. On later folds, the isolated tilt condition included rotation, translation and scale. In this control the T1 word count predictor was fixed and one seed was used.

| Frozen component | Original | Noise alone | Tilt | After alignment |
|---|---|---|---|---|
| T1 | 0.15712 | 0.15562 | 0.05565 | 0.15872 |
| T2 | 0.17693 | 0.18315 | 0.04435 | 0.17377 |

Tilt drove most of the collapse in this test. Artificially hiding both hands plus camera corruption still left T1 at 0.13044 after correction. Rotation cannot recover missing observations.

Source · pose_views.py / basis, simulate, disagreement and level. Factor controls in pose_factors.py.

## 07 / How we defined a motion boundary

**Visibility crop.** If at least four frames contain either hand, keep the interval from the first to last visible hand, inclusive. Otherwise keep the original clip. This removes obvious tracking gaps at the edges. A visible hand can still be resting.

**Motion crop.** Work on the aligned visibility interval of length L. For each hand with at least five valid detections, use its wrist and five fingertips in xy relative to the shoulder midpoint. Linearly interpolate their positions, smooth over time with a Gaussian of σ = 2 frames and take the RMS temporal gradient divided by median shoulder span, floored at 0.05. Use the larger hand energy at each frame. One active hand can preserve the clip.

For L ≥ 25 let p be the 90th percentile of that energy. Define activity by e > max(0.004, 0.23p). Require p > 0.012 and at least four active frames. Count quiet frames up to the first and after the last active frame. For an edge with n ≥ 6 quiet frames, remove min(floor(L/5), n − 3). Keep shorter edges and every interior pause.

**Example.** With 100 retained frames, 15 quiet at the start and 4 at the end, remove 12 and 0. If 35 were quiet at the start, the cap would limit the removal to 20. This is a conservative movement heuristic. A still sign can carry meaning.

| Data | Visibility removal, raw frames | Further clips shortened | Further removal, remaining frames |
|---|---|---|---|
| T1 train | 6.55% | 73 / 281 | 1.39% |
| T1 test | 3.96% | 18 / 50 | 2.14% |
| T2 train | 17.54% | 289 / 1,737 | 2.17% |
| T2 test | 17.65% | 10 / 124 | 0.69% |

Earlier Crop variants changed queries at inference. Trim retrained on shortened clips and changed the gallery too. In Cross, only the 75% T1 query branch uses the extra crop. T2 uses it in training, reference construction and query preparation. Duration priors stay at the earlier definition.

Source · hold_frames.py / bounds, warp_data.py and warp_train.py.

## 08 / The two feature pipelines

The original five encoders and the later motion networks do not receive the same tensor. Both reduce the raw anatomy to 80 locations. Selected indices are 0–20 left hand, 21–41 right hand, 42–61 lip contour, 62–71 eyes, brows and nose, 72–79 paired shoulders, elbows, wrists and hips. Knees, ankles and feet are absent. Four extra facial anchors and pose confidence were cached for audit. There is no controlled all-543 versus selected-80 score in these runs.

**Fill and normalize.** Preserve the original hand-visibility mask. Interpolate missing coordinates over time. Keep never-observed landmarks zero after normalization. Subtract the per-frame shoulder midpoint in xy and scale by clip-median 2D shoulder span, with an epsilon guard. Center pose depth at the shoulders, hand depth at each wrist and facial depth at the nose. The trackers use different depth origins, so a single shared depth offset can invent relative motion.

**The original 830-channel representation.** Concatenate 240 positions, 240 first differences, 240 second differences, 80 speed magnitudes and 30 distances from ten fingertips to three face anchors in xy. The implementation suppresses velocity across absent observations. When biometric scrubbing is enabled, face offsets and static anatomy cues are reduced and fingers rescaled around the wrist. Hand-to-face distances are measured first so proximity survives the change.

**Early training augmentations.** The original BiLSTM T1 configuration specified temporal warping with probability 0.70, speed range ±20%, finger dropout 0.35 with at most two fingers, face masking 0.20, affine jitter 0.50 up to 8° and resting-hand dropout 0.35. Random mirroring and part CutMix were disabled in that T1 recipe. Later models use the feature-space distortions in sections 17 and 22.

**Why redesign this?** The same finger pose can occur at two locations. Conversely the wrist can follow the same path with a different finger configuration. The newer representation separates local articulation from body-relative trajectory and makes uncertainty in detected hands explicit. This also lets us share a hand projection while retaining two ordered streams. The redesign accompanied new learning objectives and schedules. The gain from replacing 830 channels alone is unknown.

**Stored versus consumed.** The common later cache stores both timelines with 328 channels for each task. T1 reads all 328. T2 slices the first 288. Statements that the final T2 model consumes lip movement confuse the cached tensor with the actual input.

Source · preprocessing.py / interpolate_nans, normalize_body_frame and compute_kinematic_features. pose_views.py / encode. warp_predict.py / main.

## 09 / The exact 328-channel tensor

After the crop and body normalization, the default level branch smooths each coordinate with a Gaussian of σ = 1.15 frames. The feature builder emits **right hand first**, then left, reversing the order in the selected coordinate array. This matters for the reconstruction target.

| Per hand | Width | Construction |
|---|---|---|
| Finger positions | 60 | Subtract the wrist from 20 points. Divide by median visible wrist-to-middle-MCP distance, floor 0.04. Multiply local z by 0.65. |
| Finger directions | 45 | Three successive 3D differences per finger, divided by their norm with a 0.035 floor |
| Shape | 20 | Ten pairwise tip distances, five tip-to-wrist and five tip-to-finger-base distances |
| Bend | 10 | Two adjacent direction dot products per finger |
| Trajectory and tracking | 9 | Blended wrist xy, wrist relative to nose xy, pose wrist xy, elbow xy and reliability |
| Total | 144 | 135 articulation + 9 trajectory and confidence |

**Handling gaps.** Reliability r is the observed wrist mask smoothed with σ = 2. The 135 articulation channels are multiplied by r. The wrist is r × hand wrist + (1 − r) × pose wrist in xy. This retains coarse movement while reducing trust in invented finger paths. It does not reconstruct the true missing hand.

T2 width = 2 × 144 = 288. T1 adds 20 lip points × 2 coordinates, centered per frame, divided by eye separation with a 0.10 floor and time-centered per coordinate. This yields 328. Clip features to [−4, 4].

**Two timelines.** Per hand, combine wrist displacement with 0.65 × mean absolute articulation change × reliability. Smooth the maximum over hands and cap at its 95th percentile with a floor. Integrate e + 0.65 mean(e) + 0.0001 and normalize cumulative progress. Interpolate on this grid and on a uniform grid. The offset gives low-motion holds time support. Resample to 96 T1 or 48 T2 steps.

Training-set channel means and standard deviations come from the uniform view. Floor standard deviation at 0.035, standardize and clamp to [−5, 5]. The final T2 matcher uses uniform samples. The motion grid is still useful in training.

## 10 / Which input changes actually worked?

We screened four preprocessing recipes using seed 943. Each value below averages F0 and F1 in the original and shifted conditions, with equal weight. This is a selection experiment. The numbers should not be compared directly to five-fold clean means.

| Recipe | What changed from the preceding row | T1 | T2 |
|---|---|---|---|
| Level | Clip alignment, basic smoothing and palm scale | **0.17323** | 0.21626 |
| Jitter | Add a separately transformed and realigned training view | 0.16709 | **0.22542** |
| Smooth | Three-frame median cap ±0.10, σ 1.85, scale over four palm rays | 0.16070 | 0.22160 |
| Anchor | Extra face-relative scale and trajectory features in place of explicit pose wrist and elbow inputs | 0.16861 | 0.21655 |

**The choice differed by task.** We selected Level for the retrained translator and Jitter for recognition. T2 Jitter beat Level by 0.00916 on the selection statistic. T1 Jitter lost 0.00614. Smooth changes several things, so we cannot attribute its loss specifically to smoothing. Anchor still uses shoulders and pose wrists during alignment.

Camera simulation uses three rotations of ±22°, signed 15–37° and ±14°, uniform scale 0.83–1.20, translation up to 0.08 per axis and Gaussian coordinate noise σ 0.008. The training perturbation uses a different seed range from the evaluation perturbation. During T2 fitting the view mixture uses α = min(1, 1.35U), U uniform on [0,1]. The cached transformed view is fixed per clip. The mixing weight and subsequent time and feature distortions change per draw.

![Recovery under simulated camera changes](../figures/07_alignment.png)

Source · pose_study/T1_choice.json, T2_choice.json, pose_train.py and pose_views.py.

## 11 / Starting point and checkpoint selection

The semifinal recipe trained a T2 classifier and initialized a matching T1 encoder from its full-data weights. T2 pooled the early, middle and late thirds and an attention-weighted summary before classification. T1 used an auxiliary CTC alignment head and a two-layer causal Transformer decoder generating successive tokens. CTC encourages order-preserving paths without frame labels. It can be restrictive when written order differs from signing order.

| Encoder | Inductive bias | T1 F0–1 | T2 F0–1 | T2 with two verifiers |
|---|---|---|---|---|
| BiLSTM | Recurrent context in both directions | 0.08462 | **0.15880** | **0.21569** |
| Transformer | Global self-attention | 0.09151 | 0.14033 | 0.21094 |
| Squeezeformer | Temporal convolution, attention and sequence reduction | **0.11515** | 0.13892 | 0.19434 |
| QuartzNet | Separable 1D convolutions with wider kernels across stages | 0.06154 | 0.15533 | 0.20199 |
| Region ST-GCN | Four graph streams for the two hands, face and upper body, followed by temporal mixing | 0.06412 | 0.12311 | 0.19921 |

These are the archived benchmark rows. Each task has a different winner. A submission pairs the tasks, so the highest public BiLSTM score does not imply the best translation model. The verifier column adds post-training scoring signals and cannot be described as standalone network accuracy.

**Overnight export was a separate decision.** F0 nominated an epoch. F1 compared that candidate with the schedule end. The full-data fit exported the winner. Selected T1 / T2 epochs were BiLSTM 200 / 96, Transformer 200 / 150, Squeezeformer 175 / 60, QuartzNet 120 / 100 and ST-GCN 120 / 100. For example, the BiLSTM T2 score at 96 was 0.17804 versus 0.16780 at 150 on F1. This two-checkpoint choice differs from retrospectively taking the best F1 epoch.

For the original three architectures T1 selection used the earlier full T2 initialization. Full T1 training could receive a newly selected T2 checkpoint. Therefore the overnight public changes cannot be attributed solely to training duration.

Source · dec18/comparison.md, run_finals_overnight.py and overnight/*/track*/selection.json.

## 12 / Early decoding and public evidence

The original T1 decoder could generate one greedy continuation or retain three active hypotheses with beam search. Test-time augmentation (TTA) resampled the same landmark sequence at different lengths. Joint decoding combined compatible token distributions step by step. The consensus selector chose the candidate with greatest summed agreement against the pool, using equal chrF++ and ROUGE-L weights. Joint candidates entered twice. This rewards consensus even if the hypotheses share an error.

In the overnight runner BiLSTM used beam 3 with joint decoding off. Other models used beam 1 with joint decoding enabled. The T1 joint scales were 0.9, 1.0 and 1.1. T2 averaged results across 0.85, 1.0 and 1.15 except Transformer, which used 1.0. Cross uses a different decoding path.

| Submitted recipe, in reported order | Public score | Interpretation |
|---|---|---|
| Squeezeformer / Transformer / BiLSTM first | 0.01684 / 0.03225 / 0.04192 | Baseline spread |
| BiLSTM beam 3 / Transformer second | 0.04410 / 0.03241 | +0.00218 and +0.00016 against the first uploads |
| Overnight Squeezeformer / Transformer / BiLSTM | 0.01136 / 0.04044 / 0.01676 | Transformer improved. The other two regressed. |
| Region ST-GCN / QuartzNet | 0.02322 / 0.03526 | Neither displaced beam 3 |
| BiLSTM motion / Squeezeformer translation | 0.05398 / 0.03675 | Public milestones from the team |
| Cross | **0.20539** | First in the supplied snapshot. Private result unknown. |

![Reported public milestones](../figures/01_public.png)

**What happened to smaller tweaks?** Weighted Squeezeformer consensus scored 0.11511 against 0.11515 on F0–1. A masked last-epoch comparison went from 0.08652 to 0.09511 on F2 and 0.07655 to 0.08078 on F3. It helped those two runs without establishing a five-fold win.

The reported public list is incomplete relative to the entry count. The early motion-final file was absent at audit time. We retain its reported score without claiming an exact recoverable blend. The name alone cannot identify the two source files supplied to the assembler.

Source · evaluation/submission.py, motion_match and translation_comparison records. The leaderboard figures are team-supplied.

## 13 / T1 before the adaptive translator

**Transfer versus training from scratch.** A GRU word decoder scored 0.09915 on five folds. Initializing from recognition produced 0.09862. Predicting recurring concepts while masking some decoder history reached 0.09434, subwords 0.08953 and adding isolated signs directly 0.08925. Transfer helped replay slightly, 0.07373 → 0.07798. These runs do not justify requiring T2 initialization for every translator.

**Retrieval offered a different optimization target.** Learn to predict text overlap using distances between movement clips, then select a training sentence. Segment features compare parts of the movement. RankFusion combines four rankings. DecoderRank rescores the top 12 phrases with three neural decoders. A gate can fall back to generation if retrieval agreement is weak.

| Selection method | Five-fold T1 | Replay | What changed |
|---|---|---|---|
| Phrase retrieval | 0.14225 | 0.10606 | Full-sentence candidates |
| Segment overlap | 0.14910 | 0.13061 | Learn word and character overlap with segment features |
| Agreement | 0.15605 | 0.13066 | Agreement between matchers |
| RankFusion | 0.15733 | **0.13632** | Combine rankings |
| DecoderRank | **0.16242** | 0.12938 | Conditional neural scores over shortlist |
| ConfidenceGate | 0.16183 | 0.12927 | Permit generation when retrieval is weak |

![Sentence methods across two evaluations](../figures/04_translation.png)

**Why continue past 0.16242?** In the following stream study the selected ranker exactly matched four held-out references. Those were all four references available verbatim in their training libraries. It could get partial overlap by selecting similar sentences but could never construct an unseen sentence. The direct speed model produced 91 out-of-library sentences among 281 queries. Its score fell from 0.11020 to 0.08651 on reversed frames, 0.08933 on shuffled frames and 0.02751 on a different clip. The decoder did use motion content and order.

Source · translation_lab/comparison.md and stream_lab/RESULTS.md. The HTML archive includes the original fold rows.

## 14 / T1 vocabulary, augmentation and generation

We tested the hypothesis that unrelated dictionary labels add noise by pretraining a dedicated encoder on a fold-specific shared-word subset. The complete sentence targets stayed unchanged. The table averages seeds 42, 137 and 2026 over five folds. Reranking uses a fixed candidate set, so this test separates the encoder’s effect on candidate choice from its ability to generate a sentence.

| Pretraining and augmentation | Direct | Direct replay | Reranked | Reranked replay |
|---|---|---|---|---|
| Full dictionary | 0.10228 | 0.07901 | 0.15816 | 0.13082 |
| Shared words | 0.09863 | 0.08845 | **0.16058** | **0.13335** |
| Full + speed | 0.10175 | 0.07828 | 0.15747 | 0.13024 |
| Shared + speed | **0.10557** | **0.09449** | 0.15929 | 0.13273 |

Shared-only pretraining gained 0.00242 for reranking, 10/15 comparisons, paired interval [+0.00037, +0.00450]. Direct generation lost 0.00365 without speed variation. Full versus shared-only CTC targets gave 0.09170 versus 0.08079. Removing that alignment loss in the matched recipe gave 0.10935. We did not carry shared-only filtering into the final adaptive vocabulary.

**Augmentation was task-dependent.** Speed factors 0.82–1.18 gave shared direct generation +0.00693, but the interval crossed zero. Brief hand occlusion gained 0.00774 over two seeds. Time and finger masking gained 0.00349, also uncertain. Joining full clips and sentence targets lost 0.00489 against the otherwise matched augmentation at seed 42. This differs from synthesizing short sequences with known boundaries.

**First parallel generator.** We used 60 steps per sentence and 20 per isolated sign. A temporal CNN and bidirectional GRU supplied features for word positions. The decoder predicted all positions at once using a ridge estimate of the number of words. At seed 42, sentence-only reached 0.13333, auxiliary dictionary 0.13514 and synthetic four-sign practice 0.13770. Combining those three predictions gave 0.14979. This last result is an **ensemble**, not a single model trained on all three losses.

Source · stream_lab/methods.md, stream_lab/RESULTS.md and transfer_lab/METHODS.md.

## 15 / How the final translator computes a word

**Input path.** For each of 96 steps, one shared Linear(144,64) → LayerNorm → GELU maps each hand independently. A separate Linear(58,48) receives both nine-channel body vectors and the 40 lip channels. Thus the trajectory cues reach the model via each hand and again through joint context. Concatenate 64 + 64 + 48 = 176 and project to 160 with normalization and dropout 0.12.

**Temporal encoder.** Two residual temporal blocks use dilation 1 and 3. Each applies pre-normalization, a width-3 depthwise temporal convolution, pointwise expansion to twice the width, a gated linear unit and dropout. A bidirectional GRU with 96 units per direction gives H ∈ R^(96 × 192). The context depends on the entire recording.

**Learned progress.** At each step predict r(t) = softplus(w·H(t) + b) + 0.25. Set c(t) = [cumulative sum of r through t − 0.5r(t)] / sum of all r. Progress increases monotonically. Small rates assign more frames to one region of progress. For candidate length k and zero-based slot j, define b(j,t) = −[(k c(t) − j − 0.5) / 0.64]². Softmax over time and pool H to get a local vector. This is a soft temporal region, not manual sign segmentation.

**Context and classifier.** Project local vectors and H to 96-dimensional queries and keys. Attention logits equal QKᵀ / 10 + 0.40 max(b, −22). Concatenate the local vector with the attention-weighted context. Project 384 → 192, normalize and apply dropout 0.20. Logits are 24 times cosine similarity to learned 192-dimensional word vectors. The code allocates up to 11 positions. Only the first k are decoded.

**Why it matters.** A long hold no longer has to occupy the same fraction of the output as of the video. Context attention can look beyond the local interval. The monotone bias still limits reordering, and no part of this design ensures semantic correctness.

**Tensor trace at full-data inference.** A batch of B clips goes from B × 96 × 328 through B × 96 × 160 and B × 96 × 192. For each proposed length the slot decoder can score B × 11 × 1,859. The shortlist retains 12 scores per slot. This is how we can reconsider length without rerunning the GRU.

Source · deep_text.py / SegmentTranslator, finals_encoder_sweep.py / TemporalBlock. Cross uses two earlier adaptive checkpoints and two aligned Level checkpoints.

## 16 / What the decoder trace showed

**Length selection can override duration.** We replayed the stored shortlists across lengths 2–11 and verified the output against the saved decisions. In a failure we reviewed, both duration estimators favored three positions, but the mean log support for the words was high enough at two positions to outweigh the duration terms. The selected answer omitted the object of the action.

**Forcing the correct length would not have recovered the sentence.** A required word was absent from all four fitted vocabularies. The decoder cannot emit a word outside its vocabulary. Also, transition bonuses can change which word wins a position after length selection.

**Semantic errors remain possible.** Shared terms can earn overlap credit even when a prediction reverses the meaning of the reference. Of 281 held-out sentences, eight matched exactly and 70 shared no word with the reference.

Source · Score-level reconstruction in verify.py. Individual reference strings, labels and per-example scores have been omitted from this repository edition.

## 17 / T1 training and inference are different

**Training uses the known target length.** Draw 32 real sentences with replacement. Interpolate uniform and motion grids with a per-example motion weight drawn from [0, 0.65]. Build 16 synthetic sequences of 2–7 isolated clips, with relative durations sampled from 0.55–1.45 and renormalized. Map each into 96 samples with linear interpolation. The joins give a progress target. The real sentences have no word timestamps.

Distort both streams by a sinusoidal time displacement of at most 0.067 of the timeline. Drop feature channels with probability 0.115 and mask up to five adjacent steps. Warp synthetic progress targets with the inputs. Optimize real token cross-entropy + 0.45 synthetic token cross-entropy + 3 mean absolute synthetic clock error. Label smoothing is 0.055. AdamW uses peak LR 0.0018, weight decay 0.02, OneCycle over 1,350 updates and gradient norm cap 1.5. The seeds are 943 and 287. Full-data fits use 1,583 single-token clips, 1,859 vocabulary entries and 763,025 parameters per neural model.

**Inference must estimate length.** Ridge with α = 0.5 predicts word count from log(1 + active frames). A 240-tree ExtraTrees regressor uses duration, energy, motion peaks and displacement summaries from wrists, fingers and lips at two smoothing scales. Its tree predictions become a distribution over 2–11 through Gaussian kernels with width 0.75. Training rows alone fit both estimators. The extra edge crop does not refit them.

**Four checkpoints vote by spelling.** Each proposes its top 12 tokens per slot per length, softmaxed within that shortlist. The old aligned branch uses 12.5% per seed. Level on optionally cropped queries uses 37.5% per seed. Map IDs to words before summing. Neither probability is calibrated against the entire vocabulary.

**Choose k, then the path.** Maximize mean log best-word support + 0.48 log(0.02 + tree mass at k) − 0.08 × distance from rounded ridge length. For this k, dynamic programming maximizes summed log word support plus 0.55 log(1 + min(3, bigram count)) per transition, including sentence start. Subtract 3 for immediate repetition. Counts use only training phrases. The decoder does not rerank lengths with the final path score.

Source · deep_text.py, pose_train.py, pose_duration.py, deep_decode.py, hold_text.py, transfer_paths.py.

## 18 / Which T1 changes moved the metric?

| Translation recipe | Five folds | Replay | Key distinction |
|---|---|---|---|
| Paired | 0.15375 | 0.16057 | Six earlier slot generators, two seeds |
| Ordered | 0.15572 | 0.16499 | Global path search over their candidates |
| Replace | 0.16859 | 0.13781 | Substitute strong slot evidence into retrieved phrases |
| Earlier Switch | 0.16704 | 0.15676 | Choose generation or retrieval |
| Adaptive seed 943 / 287 | 0.15933 / 0.16749 | 0.15164 / 0.16168 | Individual word models |
| Adaptive direct | 0.18261 | 0.16932 | Average both models, ridge length |
| Blend with earlier slots | 0.18574 | 0.16573 | Additional predictions improve clean only |
| Forest | 0.18487 | 0.17472 | Tree-based length |
| Length search | **0.18936** | 0.17728 | Include visual word confidence |
| Oracle length | 0.19865 | 0.19221 | Diagnostic using reference lengths, ineligible |
| Cross T1 | 0.18793 | **0.17894** | Earlier + aligned/cropped word votes |

**The largest later change was the adaptive training recipe.** Against Ordered, direct gained 0.02689 and won all five folds. Earlier training used 420 updates and 60 steps. The later recipe changed input resolution, training duration, synthesis, clock and features. On the smaller matched screen, fixed synthesis scored 0.15433, variable duration 0.15699 and adaptive 0.16265 at update 1,350. Adaptive includes motion resampling and boundary supervision. Isolating only the clock would require a more specific ablation.

**What inference added.** Length search gained 0.00675 over direct, but its paired interval includes zero. Ridge length MAE was 0.922 words versus 0.744 for the forest. A character spelling probe recovered 0 of 234 unseen occurrences and scored 0.10019 versus 0.16265 on its two-fold comparison. The oracle still missed most exact sentences. Word selection remains a substantial bottleneck.

Source · transfer_lab and deep_study comparisons. The searchable archive includes spotting, risk, edit, analogy, duration and all seed-level rows.

## 19 / T2 moved from classification to matching

**Why the change?** A classifier learns an output direction for each sign. Most directions have just one positive recording. A shared distance model can instead learn how to compare two examples across labels, then use the labeled training bank at prediction time. Its main limitation is that a poor or atypical reference can still represent the entire class.

| Early T2 experiment | F0 | Replay | Interpretation |
|---|---|---|---|
| BiLSTM | 0.12702 | 0.09556 | Classification baseline |
| Motion templates | 0.14574 | 0.13003 | Compare motion trajectories directly |
| BiLSTM + motion | 0.12799 | 0.08978 | Fusion lost on replay |
| Learned pair verifier | 0.10963 | 0.11651 | Learn same-label evidence from pairs |
| Few-shot run | 0.12361 | 0.13518 | F1 was 0.17905 |
| Anatomy distances | 0.13740 | 0.11330 | Hand structure and relative position |
| Motion tree | 0.18562 | 0.13360 | Rerank distance features |
| Shape + motion + network | 0.17328 | 0.14271 | Complementary learned and hand-crafted scores |

**How verification worked.** An early template matcher used a coarse five-bin search followed by band-limited DTW for close examples. A later hand-crafted temporal verifier divided the sequence into ten bins and measured Euclidean DTW within ±3 as well as bidirectional nearest-segment distances. The tree reranker normalized each cue relative to nearby references, excluded self-pairs and retained positives, near negatives and random alternatives. A monotone histogram gradient booster learned same-sign scores. For each class keep its best reference.

![Five-fold recognition milestones](../figures/05_recognition.png)

**Why not keep adding encoders?** On F0–1, three original encoders averaged to 0.15771 and five to 0.16450. With verifiers the three scored 0.21498 and five scored 0.19981. BiLSTM plus verifiers alone reached 0.21569. Correlated errors and scale differences mean that adding another score source can reduce the quality of the final ranking.

Source · motion_match, alignment and fewshot validation JSON, finals_rerank.py, finals_temporal.py and dec18/comparison.md.

## 20 / T2 architecture and data experiments

**Use all clips or balance by deletion?** The BiGRU, dilated TCN and convolution-attention score ensemble reached 0.19002 on F0–1 with all available examples versus 0.12681 with one random clip per label. On F2–4 it was 0.15428 versus 0.08605. On replay it was 0.17308 versus 0.07043. Subsampling changed both learning and the gallery. We retained repeated recordings and subsequently used class-based sampling.

**Do saved augmentations help?** BiLSTM single-speed evaluation gave 0.12702 and 0.18982 online versus 0.11715 and 0.15697 with four stored variants per training clip. The two-fold mean fell 0.15842 → 0.13706. This fixed-bank run is different from the multiscale BiLSTM row in section 11. Later cached second views still receive fresh online distortions.

| Later T2 representation | Five folds | Replay |
|---|---|---|
| Regional + temporal CNN + two verifiers, Common | 0.19340 | 0.17237 |
| Global temporal pyramid | 0.18998 | 0.17116 |
| Ordered pairs, Tuples | 0.19382 | 0.17502 |
| Tuples + hand gap, Drop | 0.17939 | 0.18348 |
| Gap + feature-statistic mixing, Full | 0.19460 | 0.16437 |
| Right hand only / mouth only | 0.15287 / 0.05353 | 0.13285 / 0.03336 |
| Added lip channels | 0.17650 | 0.15338 |
| Eight non-mouth modes averaged | 0.20083 | **0.19573** |
| Common + Tuples | **0.20435** | 0.18409 |

The earlier tuple network used 20 steps, five bins and ten ordered pairs. It learned order-sensitive matches within a clip and flexible best matches between clips. Some rows average three seeds and others use one. They are historical recipe comparisons. The 0.26375 score sometimes quoted for regional + TCN + dual is **T2 only on F0–1**, including BiLSTM. It is not a five-fold combined result.

Source · offline_bilstm/comparison.json, dec18, translation_lab and transfer_lab comparisons.

## 21 / T2 prediction trace and DTW recurrence

For each query and reference, use only the uniform view, standardize with the training checkpoint’s statistics and run the encoder. Reshape the 48 × 128 hidden states as 16 × 3 × 128. Average triples, then L2-normalize each 128-vector. This yields two ordered sequences of 16 descriptors. The final matcher bypasses the pooled classification and density scores.

**Local cost.** C(i,j) = max(0, 1 − q(i) · r(j)). Fixed timing takes the average diagonal cost. DTW starts with D(0,0) = 0, infinite non-origin boundaries and a band of four intervals around the diagonal.

> D(i,j) = C(i,j) + min{D(i−1,j), D(i,j−1), D(i−1,j−1) + C(i,j)}. The distance is D(16,16) / 32.

Horizontal and vertical steps count once. A diagonal advances both sequences and counts twice. The total weight is therefore 32 for every legal complete path. The four-bin band controls over-stretching. No path can reverse the movement.

![Timing schematic, illustrative](../figures/18_dtw.png)

**Class aggregation.** Negate distances so higher is better. Take the maximum reference score per label. For each query and seed divide (score − best) by max(0.000001, best − tenth). The best class becomes zero and the tenth approximately −1. Average the two normalized score vectors, then take argmax over all 1,498 labels. These scores are not probabilities.

**Why average scores before choosing a label?** Two seeds can disagree on the best label, producing a tie under majority voting. Normalized score averaging uses the margins to resolve that disagreement. Section 27 compares each seed and the ensemble on held-out clips.

Source · hold_predict.py / distance and frame_compare, score_finals_alignment.py / relative.

## 22 / What the final T2 network learned

**Encoder.** Per time step, apply a shared 144 → 64 projection with LayerNorm and GELU to each hand. Separately project 18 body and reliability channels to 32. Concatenate to 160 and project to 128. Three residual temporal blocks use width 3 with dilations 1, 2 and 4. Their stacked receptive field is 15 resampled steps before pooling. The output Z has shape 48 × 128.

**Training batches.** Draw 96 distinct labels per step, giving repeated labels fourfold sampling weight. For each label draw two different recordings when possible. Otherwise take two independent transformations of the singleton. This supplies 192 observations. Mixing a clean and a realigned camera view is followed by interpolation between the uniform and motion grids, smooth time warp, shift and stretch, a masked interval of up to seven steps, 12% feature dropout and Gaussian noise σ = 0.025 in standardized space.

| Loss term | Implementation and purpose |
|---|---|
| 1.00 global | Concatenate mean, standard deviation, two half means and four quarter means. Project 1,024 → 256 and normalize. Symmetric in-batch cross-entropy on paired similarities, temperature 0.08. |
| 0.60 ordered pairs | Average six bins. For each of 15 ordered pairs concatenate a, b and b−a. Project 384 → 128 → 64. Average best pair matches in both directions. Symmetric contrastive loss at 0.07. |
| 0.50 memory | Compare positive pairs to previously seen other-label embeddings at 0.075. Exclude same-label and unseen entries. Normalize memory updates with 35% old and 65% current. |
| 1.50 restoration | Project each 128-vector to 144. Smooth L1 only on hidden time positions, targeting the clean first hand block, the right hand. |

**Optimization.** AdamW, peak LR 0.00125, weight decay 0.025, OneCycle over 1,500 updates, gradient norm cap 2. Each Dense model has 472,880 parameters. The final Trim recognition checkpoints have no DTW training penalty. The global and pair heads shape the local Z representations during learning. Their scores do not enter the final DTW decision.

Source · deep_rec.py / Dense, augment and negative_loss, transfer_match.py / episodes and match, pose_train.py / train_rec.

## 23 / Why density correction and Core existed

Some references are close to many unrelated queries. The earlier density correction measures that tendency entirely inside the training bank. For each reference take its ten nearest different-label neighbors. Subtract half their mean similarity from query-reference similarity before class pooling. Apply this separately to global and pair scores. A term constant for the query alone could not alter its class order.

| T2 scoring rule in the deep study | Five folds | Replay |
|---|---|---|
| New model, two seeds and two timelines | 0.20303 | 0.17918 |
| New model, uniform timeline only | 0.20493 | 0.18780 |
| Previous Common + Tuples | 0.20435 | 0.18409 |
| Previous averaged with uncorrected new scores | 0.20312 | 0.19698 |
| Density-corrected new scores | 0.20723 | 0.18761 |
| Previous averaged with corrected new scores | **0.21122** | **0.19796** |

The last row replaces 0.20312 with 0.21122 under the same blending structure. Relative to the previous model alone the gain is 0.00687. Its historical paired interval [−0.00880, +0.02182] crosses zero. The name “Density” for the combined submission also covers a substantially changed translator.

**From Density to Pose Core.** First, rebuild the old scores after coordinate correction. The reproducible five-fold recognition recipe averages a projection-family term with an ordered-tuple term, then gives that result 50% of the vote. The remaining 50% goes to the neural mix of older and newly trained recognition scores. The projection-family term is (2 × regional/TCN family + shape verifier + motion verifier) / 4. The Complete variant also includes BiLSTM where available. Core excludes it consistently.

**A useful distinction.** The earlier T2 neural scorer combined separately normalized global and local scores at 55/45. Cross compares the 16 frame groups directly. The common word “DTW” in earlier hand-crafted work and final inference describes an alignment algorithm applied to different features.

**Example of the weights.** With no BiLSTM in Core, the regional/TCN family receives 12.5% in aggregate, shape and motion verifiers 6.25% each, the tuple term 25% and the neural mix 50%. In Crop Sync those weights are multiplied by 0.40 before adding the cropped neural and fixed-time branches. None of those verifier scores survives the final Cross T2 decision.

Source · deep_density.py, pose_score.py / reconstruct and hold_compare.py / signs.

## 24 / Every Core, Retrained and crop mixture

The first three numeric columns are clean five-fold scores. Shift, replay and shifted replay are combined metrics. These results use the older trained models. Only query preparation and inference combinations vary here.

| Recipe | T1 | T2 | Joint | Shift | Replay | Shift replay |
| --- | --- | --- | --- | --- | --- | --- |
| core | 0.18910 | 0.20949 | 0.19930 | 0.19938 | 0.18025 | 0.18381 |
| r25 | 0.18905 | 0.21192 | 0.20049 | 0.20000 | 0.18483 | 0.18413 |
| half | 0.18766 | 0.20903 | 0.19835 | 0.19828 | 0.19417 | 0.18754 |
| r75 | 0.18494 | 0.20739 | 0.19616 | 0.19237 | 0.19783 | 0.19244 |
| retrained | 0.18384 | 0.20691 | 0.19537 | 0.19229 | 0.19108 | 0.19283 |
| crop_only | 0.18266 | 0.20691 | 0.19479 | 0.19344 | 0.19263 | 0.19579 |
| crop | 0.18793 | 0.21104 | 0.19948 | 0.19866 | 0.19459 | 0.18862 |
| sync | 0.18766 | 0.20893 | 0.19830 | 0.19810 | 0.19764 | 0.19728 |
| sync_only | 0.18766 | 0.18031 | 0.18399 | 0.18269 | 0.20113 | 0.20378 |
| dtw | 0.18766 | 0.20405 | 0.19586 | 0.19759 | 0.19497 | 0.19407 |
| dtw_only | 0.18766 | 0.20913 | 0.19840 | 0.19639 | 0.20223 | 0.20511 |
| crop_sync | 0.18793 | 0.21267 | 0.20030 | 0.19952 | 0.20127 | 0.20182 |
| crop_sync_only | 0.18793 | 0.18428 | 0.18610 | 0.18513 | 0.20184 | 0.20511 |
| crop_dtw | 0.18793 | 0.20796 | 0.19795 | 0.20002 | 0.19861 | 0.19861 |
| crop_dtw_only | 0.18793 | 0.21307 | 0.20050 | 0.19664 | 0.20943 | 0.20968 |

**Reading the names.** r25, half and r75 give Retrained 25%, 50% and 75% against Core. On T1, Core already averages old and Level. Thus half has effective old/Level weights of 25/75. Crop uses that weighting but supplies cropped Level predictions. It leaves the old aligned branch and duration prior intact. Crop_only uses the cropped retrained branch on its own.

**Recognition mixtures.** Without crop, sync and dtw replace 20% of the half blend with fixed-time or flexible frame scores. With crop, the base is 50% Core and 50% cropped Retrained. Thus crop_sync = 40% Core + 40% cropped Retrained + 20% fixed-time scores. A matcher suffix _only replaces the entire recognition vote. All crop_sync and crop_dtw variants keep the same cropped sentence blend.

**Naming trap.** The comparison called Crop DTW in the subsequent study corresponds to **crop_dtw_only** here. The 20% crop_dtw row did better on shifted folds but worse on clean and replay. Mixing only 20% DTW is not an approximation that preserved its ranking benefits.

Source · hold_study/scores.json, hold_text.py and hold_compare.py. Every numeric cell above is generated from the saved score record.

## 25 / Training on trimmed inputs and DTW

**Baseline** denotes the earlier query crop. **Trim** extends the crop to real training clips, isolated clips for synthesis, augmented recognition views and references. **Warp** keeps Trim and adds a DTW contrastive loss. The models use separate encoders. Each arm reuses the same splits, step budgets and seeds.

| Recipe | T1 | T2 | Joint | Shift | Replay | Shift replay |
| --- | --- | --- | --- | --- | --- | --- |
| baseline_sync | 0.18793 | 0.21267 | 0.20030 | 0.19952 | 0.20127 | 0.20182 |
| baseline_dtw | 0.18793 | 0.21307 | 0.20050 | 0.19664 | 0.20943 | 0.20968 |
| baseline_hybrid | 0.18793 | 0.20796 | 0.19795 | 0.20002 | 0.19861 | 0.19861 |
| baseline_solo | 0.18266 | 0.20691 | 0.19479 | 0.19344 | 0.19263 | 0.19579 |
| trim_sync | 0.18623 | 0.21376 | 0.19999 | 0.19532 | 0.20494 | 0.18801 |
| trim_dtw | 0.18623 | 0.21917 | 0.20270 | 0.19607 | 0.21253 | 0.19901 |
| trim_hybrid | 0.18623 | 0.21045 | 0.19834 | 0.19574 | 0.19849 | 0.19148 |
| trim_solo | 0.18518 | 0.20646 | 0.19582 | 0.19310 | 0.18878 | 0.18147 |
| warp_sync | 0.18487 | 0.21079 | 0.19783 | 0.19494 | 0.19507 | 0.18395 |
| warp_dtw | 0.18487 | 0.21499 | 0.19993 | 0.19302 | 0.19281 | 0.18556 |
| warp_hybrid | 0.18487 | 0.21053 | 0.19770 | 0.19477 | 0.19454 | 0.18745 |
| warp_solo | 0.18321 | 0.20170 | 0.19246 | 0.19417 | 0.18910 | 0.18457 |
| Cross | 0.18793 | 0.21917 | 0.20355 | 0.19940 | 0.20943 | 0.20614 |

**Column definitions** follow section 24. Sync is a 20% fixed-time mixture. Hybrid is a 20% DTW mixture. DTW uses only the flexible matcher for T2. Solo removes the old T1 branch and uses the ordinary density-corrected neural score for T2. Within an arm the three non-solo rows share translations. Comparing Sync to DTW therefore changes two things, matcher type and its weight.

**What the extra training loss did.** Every fourth update pool each view into six normalized segments. Compute cosine costs and select the cheapest of 571 monotone paths within a one-bin band. Backpropagate through the selected path costs. Add 0.4 times symmetric contrastive cross-entropy at temperature 0.08. T1 pairs distorted views of the same real sentence. T2 pairs views of the same sign. The test matcher instead uses 16 bins and a four-bin band. Warp DTW lost to Trim DTW on all four reported aggregate conditions.

**Cross construction.** Copy the baseline cropped T1 answers and trim_dtw T2 answers by task and aligned sequence ID. That selection was made after seeing the five regular folds. Cross led this table on clean folds. Baseline Sync led on shifted folds, Trim DTW on replay and baseline DTW on shifted replay.

Source · warp_study/summary.json and cross.json. Here baseline_sync means Crop Sync, not the uncropped sync of section 24.

## 26 / Which changes have strong evidence?

We recomputed the following comparisons using saved predictions. For each of 2,000 draws, sample held-out clips with replacement within each fold. Give the same clips and multiplicities to both sides, recompute the task metric and average the five differences. The interval is the central 95% of these differences. Positive means the first option scored higher.

| First minus second | Mean Δ | 95% paired interval | Folds won |
|---|---|---|---|
| T1 adaptive direct − Ordered | +0.02689 | +0.01126 to +0.04003 | 5/5 |
| T1 search − direct | +0.00675 | −0.00219 to +0.01533 | 3/5 |
| T1 search − forest | +0.00449 | −0.00337 to +0.01120 | 4/5 |
| T1 query crop − same half blend | +0.00026 | −0.00177 to +0.00203 | 3/5 |
| T1 crop blend − crop only | +0.00526 | −0.00054 to +0.01274 | 4/5 |
| T1 trim training − earlier crop | −0.00170 | −0.00811 to +0.00437 | 1/5 |
| T1 Warp − Trim | −0.00136 | −0.00707 to +0.00393 | 2/5 |
| T2 trim DTW − trim fixed | **+0.03033** | **+0.01536 to +0.04441** | **5/5** |
| Same T2 contrast, shifted | +0.03049 | +0.01458 to +0.04527 | 5/5 |
| T2 DTW both seeds − 943 | +0.00495 | −0.00609 to +0.01512 | 4/5 |
| T2 DTW both seeds − 287 | −0.00175 | −0.00911 to +0.00526 | 1/5 |

The T2 timing control uses the same trained weights, query preparation, reference gallery, normalization and ensemble. Only the distance changes. This is the cleanest support for an inference decision. The T1 direct comparison supports the recipe as a whole. We changed several training variables together. The confidence intervals condition on fixed predictions and omit retraining, signer clustering and multiple comparisons. They are exploratory, not corrected significance tests.

Source · technical/compare.py and ablation.json. Historical intervals elsewhere use their own random draws and may differ slightly.

## 27 / Recognition inference, isolated by seed

Earlier experiments compared a fixed-time ensemble with DTW-only retrieval. That comparison mixes matcher weight and alignment. This additional analysis takes the final Trim checkpoints and reads their saved **direct** fixed and DTW scores. Every row uses the same eligible references and 409 held-out clips.

| Matcher | Seed | Mean clean T2 | Mean shifted T2 |
|---|---|---|---|
| Fixed | 943 | 0.17862 | 0.17439 |
| Fixed | 287 | 0.18489 | 0.18270 |
| Fixed | Both | 0.18884 | 0.18259 |
| DTW | 943 | 0.21423 | 0.20826 |
| DTW | 287 | **0.22093** | **0.21570** |
| DTW | Both, the submitted rule | 0.21917 | 0.21308 |

**Why the seed result matters.** Seed 287 alone slightly exceeded the submitted recognition ensemble on both means. The differences are compatible with zero under the paired check. This is a retrospective observation. Picking a seed after seeing its validation performance creates selection bias. No public advantage for seed 287 has been measured.

**Did the crop itself explain the improvement?** Crop DTW obtained 114/409 and Cross 117/409. Of the 34 changed validation labels, four became correct, one became incorrect and 29 changed between wrong alternatives. Among the 22 actually shortened validation queries, the count fell 6 → 5. On 387 unshortened queries it rose 108 → 112. The net gain came from elsewhere in the system, such as the updated gallery or representation. Those two factors were not isolated.

![Earlier fixed and flexible direct distances](../figures/09_timing.png)

**Independent timing evidence.** With older networks on the original grid, fixed and DTW scored 0.18031 and 0.20913. With motion-cropped queries they scored 0.18428 and 0.21307. With the new Trim networks they reached 0.18884 and 0.21917. Timing flexibility helped repeatedly. Direct evidence for extra cropping is smaller.

Source · T2_fold*_trim_*.npz, T2_edges.json and hold_study/scores.json.

## 28 / Robustness and what 0.20539 means

| Split | T1 | T2 | Combined | T1 shift | T2 shift | Joint shift |
| --- | --- | --- | --- | --- | --- | --- |
| fold0 | 0.17196 | 0.23984 | 0.20590 | 0.16602 | 0.24065 | 0.20333 |
| fold1 | 0.20324 | 0.23493 | 0.21908 | 0.20805 | 0.22616 | 0.21711 |
| fold2 | 0.18234 | 0.17179 | 0.17706 | 0.17533 | 0.16080 | 0.16806 |
| fold3 | 0.18048 | 0.22226 | 0.20137 | 0.18592 | 0.21147 | 0.19869 |
| fold4 | 0.20162 | 0.22705 | 0.21433 | 0.19328 | 0.22633 | 0.20980 |
| retro | 0.17894 | 0.23992 | 0.20943 | 0.18591 | 0.22638 | 0.20614 |
| five | 0.18793 | 0.21917 | 0.20355 | 0.18572 | 0.21308 | 0.19940 |
| later | 0.18815 | 0.20703 | 0.19759 | 0.18484 | 0.19953 | 0.19219 |

Cross clean components were BLEU-4 0.03135, ROUGE-L 0.29737 and chrF++ 0.28726, giving T1 0.18793. Accuracy 0.28609 and macro F1 0.17456 gave T2 0.21917. Their equal-weight average was 0.20355. Replay BLEU-4 was zero even though ROUGE-L and chrF++ gave substantial partial credit. The local result is a metric value, not an exact translation rate.

**Signer and class stress.** Cross’s T1 component dropped to 0.05500 on the strict pooled signer check. Trim training reached 0.05779 there despite its lower ordinary score. The recognition component went from 69 to 73 correct of 233 for excluded signers, and 43 to 45 of 239 on novel classes compared with earlier DTW. Those are single-seed component checks. Exclusions change training volume and sometimes gallery support.

**Missing-hand mismatch.** In the earlier Density analysis, 7/153 queries were correct when no true-class reference shared the one-hand visibility pattern versus 106/256 when one did. This subgroup uses the true class and is diagnostic only. We cannot select a prediction route on this basis at inference. Difficulty and signer differences are possible confounders.

![Performance across folds](../figures/11_folds.png)

**Public result.** The reported 0.20539 led Team BOSC’s 0.15091 by 0.05448 at the supplied snapshot. The private portion is unknown. Similarity to 0.20355 does not establish that the validation design is unbiased. The clean fold range alone is 0.17706–0.21908.

Source · cross.json and the independently rescored appendix/cross_components.json. “Later” means F2–4. “Retro” means replay.

## 29 / What to defend in Q&A

**Which model change delivered the most defensible gain?** The adaptive sentence recipe gained 0.02689 over Ordered before adding length search. With length search T1 went from 0.15572 to 0.18936. Matched T2 went from 0.20435 to 0.21122 in the same project stage. Since each track weighs half, T1 supplied about 0.01682 of the roughly 0.02025 combined improvement, or 83%. The paired combined interval was [+0.00822, +0.03001]. That percentage describes Ordered → Density only.

**What was the best inference change?** Under identical final T2 weights, changing diagonal matching to constrained DTW gained 0.03033 clean and 0.03049 shifted. This is different from comparing Crop Sync and Crop DTW, where a strong ensemble was replaced as well. The additional DTW training objective failed to improve the matched mean.

**Did we use test data?** We inspected unlabeled geometry and used that evidence to design a per-clip transform. We used reported public scores during development. We never needed hidden reference sentences or sign labels to estimate the transform. We should disclose this input analysis and development feedback.

**Why keep separate encoders?** Recognition uses one class per clip. Translation needs a sequence, progress estimates and context. The translator still learns from eligible T2 examples through synthetic sequences. The initial weight-transfer test did not improve its five-fold mean. We have no isolated shared-versus-separate trial holding the entire final recipe constant.

**Is Cross conclusively superior to Crop DTW?** No. The combined clean difference was +0.00305 with paired interval [−0.00070, +0.00660]. The shifted difference was +0.00276 [−0.00155, +0.00718]. We selected Cross after inspecting the folds. Its public score is direct evidence about that submission alone.

**Where is the system weakest?** Sentence vocabulary, unfamiliar signers and gallery visibility mismatches. The completion of a word path does not imply semantic correctness. The whole-clip encoder and alignment also make this an offline system without a measured streaming latency.

## 30 / How to audit this report

**Validation path.** Starting at the AIDA repository root, the experimental outputs are under outputs/finals/benchmarks. The numbered sources below correspond to the searchable HTML appendix. Each result should be cited with its task, split, seed policy and input condition. A dash is an unavailable result, not zero.

| Evidence | Records and code |
|---|---|
| Baselines and early changes | Original configs, overnight selections, submissions, motion_match, alignment, experiments, translation_audit and offline_bilstm |
| A–D | dec18, translation_lab, stream_lab, transfer_lab. Architecture sweeps, dictionary filtering, sentence selection and tuple learning |
| E–G | deep_study, pose_study, review_1628. Learning curves, duration, density, geometry and the 40-export review |
| H–I | hold_study and warp_study. Original blends, matched training arms, transfer tests and paired intervals |
| Reconstruction | study_guide/audit.py checks the CSV hash, source rows and official scorer. technical/verify.py reconstructs the two prediction decisions. technical/compare.py measures additional paired controls. |
| Numeric sources | study_guide/appendix/cross_components.json and technical/ablation.json. Original checkpoint scores stay in the project. |

**What was checked again.** The official scorer reproduced the clean, shifted and replay scores. The final hash and all 174 rows agree with the recorded source files. The separate score-level reconstruction matched 281 held-out and 50 test sentences plus 409 held-out and 124 test signs. This audit reuses cached scores. The earlier training study also reloaded eight full-data checkpoints. It logged 38 T1 and 46 T2 fits, 120,300 optimizer updates, 15,028 with DTW loss and 69 passing tests. A test-export indexing error was corrected in the collector without changing validation predictions.

**Scope.** Dates and public standings refer to the supplied December 2026 snapshot. This is a retrospective study of the finals and the inherited semifinal approach. The original semifinal leaderboard is not a matched evaluation. The HTML archive preserves older recipe labels and recommendations as historical records. The PDF is the reading copy. No new training or upload was performed for this report.
