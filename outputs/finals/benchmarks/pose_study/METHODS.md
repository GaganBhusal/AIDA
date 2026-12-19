# AIDA finals · Camera alignment and landmark preprocessing

[Findings](RESULTS.md) · [All comparisons](comparison.md) · [Protocol saved before training](PROTOCOL.md)

## Why we changed the inputs

Each detected wrist has two estimates. The hand tracker and the pose tracker are expected to agree approximately on its image position, even though they can have different depth origins. We measured the distance in the first two coordinates divided by the clip’s median shoulder width. We counted a discrepancy above 0.35 shoulder widths for each visible hand in each frame. The counts in the report use the entire clip. [The initial audit](population.json) used active spans for the scale estimate, which changes a few training counts.

The disagreement was extremely common in the unlabeled clips on both tasks. One example of the shift is that the hand tracker's wrist depth is near zero throughout the original training data, while the test wrist trajectories often lie near a tilted plane. The direction separating corresponding pose and hand wrists also tracks that plane’s normal. This is consistent with a change of coordinate frame. It does not establish who or what produced the change. Since the transformation uses the two wrist estimates, a lower discrepancy after alignment is partly expected by construction. Scoring previously labeled clips with controlled perturbations is the more informative check.

## A clip-local coordinate frame

1. Gather simultaneous hand and pose wrist detections from each clip. Estimate the depth direction from the median of their unit differences where the 3D separation exceeds 0.25 input units. A nearly zero hand wrist depth or inadequate support uses the original depth axis.
2. Fit a plane to the wrist trajectories by singular value decomposition. Use its normal only when there is sufficient movement in two dimensions and agreement with the wrist-difference estimate. Orient the axis consistently. Blend the two estimates at weights 0.55 and 0.45.
3. Project the shoulder and eye lines onto the orthogonal plane. Average their directions at weights 0.75 and 0.25. Use a cross product to complete a right-handed basis and project all landmarks into it. Apply the existing per-body-part depth normalization after the projection.
4. Preserve missing blocks as missing until interpolation. Trim inactive edges, normalize by shoulder span, encode wrist and finger motion, and keep separate uniform and movement-weighted time grids. The models use 96 steps for translation and 48 for recognition. The active features exclude knees, ankles and feet. Extra face landmarks and pose confidence in the initial audit are diagnostic only.

Each clip supplies its own transform. Participant IDs, paths, test ordering and expected sign frequencies are excluded from the model inputs. The design used aggregate statistics from the unlabeled inputs. There is no fitting against hidden labels or joint matching across test clips.

## Papers and experiments

These are local adaptations. We did not use external recordings or pretrained weights from these papers.

| Source | Decision that it informed |
|---|---|
| [Roh et al., keypoint reconstruction and anchors, LREC-COLING 2024](https://www.sign-lang.uni-hamburg.de/lrec/pub/24052.html) | Compare explicit anchors for the hand trajectory and use a combination of interpolation and visibility instead of treating every missing point as a real zero. The paper motivated the question. The depth-axis estimator here is our own. |
| [Kim et al., Keypoint based Sign Language Translation without Glosses](https://arxiv.org/abs/2204.10511) | Test separate scales for the body and fingers. The stronger filter changes palm normalization from one ray to an average across several rays. |
| [Zhang et al., View Adaptive Recurrent Neural Networks](https://openaccess.thecvf.com/content_ICCV_2017/papers/Zhang_View_Adaptive_Recurrent_ICCV_2017_paper.pdf) and [Shen et al., Cross-View Isolated Sign Language Recognition](https://openaccess.thecvf.com/content/ICCV2025/papers/Shen_Cross-View_Isolated_Sign_Language_Recognition_via_View_Synthesis_and_Feature_ICCV_2025_paper.pdf) | Compare canonical orientation and simulated changes of view. Our alignment is deterministic and operates before the encoder. A rotated landmark array cannot recreate real occlusions or perspective changes. |
| [Tobin et al., Domain Randomization](https://arxiv.org/abs/1703.06907) | Train with independently perturbed views. A separate corruption stream measures whether invariance transfers to examples withheld from that fold. |
| [Jiang et al., Skeleton Aware Multi-Modal Sign Language Recognition](https://openaccess.thecvf.com/content/CVPR2021W/ChaLearn/papers/Jiang_Skeleton_Aware_Multi-Modal_Sign_Language_Recognition_CVPRW_2021_paper.pdf) and [Liu et al., Decoupled Representation Learning](https://openaccess.thecvf.com/content_CVPR_2020/papers/Liu_Decoupled_Representation_Learning_for_Skeleton-Based_Gesture_Recognition_CVPR_2020_paper.pdf) | Separate hand articulation, motion and global placement. The face-anchor arm explicitly includes wrist displacement, velocity and fingertip location relative to the face. |

## What we trained

| Input | Changes |
|---|---|
| Level | Clip-local alignment and the previous feature representation. |
| Jitter | Level plus a second independently transformed, realigned version of each training clip. At each draw we randomly interpolate between the original and altered features, sometimes using the full alteration. |
| Smooth | Jitter plus a three-frame median used to cap spikes, Gaussian width 1.85 frames in place of 1.15 and pooled palm scale. This is a bundle of three changes. |
| Anchor | Smooth with additional face-relative scaling and wrist trajectories. The network’s trajectory inputs omit pose wrists and elbows. Shoulders and pose wrists still contribute to coordinate alignment. |

The training perturbation uses angles in the ranges ±22°, signed 15–37° and ±14°, isotropic scaling from 0.83 to 1.20, shifts up to 0.08 units and coordinate noise with standard deviation 0.008. The values represent plausible perturbations informed by the input audit. We used different random seeds for training augmentation and the shifted validation query. The training arm sees one cached extra raw view per clip and varies the mixing coefficient online. Existing time distortion and masks run online as before. For translation, only the real signed sentences receive this additional random mixing. The synthetic dictionary examples use that arm's clean preprocessing.

Track 1 uses the previous adaptive sequence model, temporal convolutions, a bidirectional GRU, attention and a monotone learned clock. Each update includes 32 real sentences and 16 synthetic sequences with known boundaries. A 240-tree length estimator uses only each fold's training sentences. We verified that the original duration probabilities were reproduced on every split. The same estimator processes the actual query view in each condition. The decoder scores lengths 2 through 11 and uses adjacent word evidence from training sentences. Track 2 uses the previous dense ordered-pair recognizer with a negative memory, masked hand reconstruction and a reference-density penalty. Each update samples 96 labels and two views per label. The two encoders train separately. See the [prior study](../deep_study/METHODS.md) for optimizer settings and losses.

We trained each arm at seed 943 on folds 0 and 1. The selection criterion was the mean of four official scores, two clean folds and the same two folds under simulated changes. We saved a choice per track before starting its later folds. Confirmation used seeds 943 and 287 on five folds, replay and full data. The fixed schedules were 1,350 steps for translation and 1,500 for recognition. No per-fold early stopping was used. Separate signer or class exclusion used seed 943. We also refit the previous shape and temporal gradient-boosted pair classifiers on each of seven splits. Their raw predictions had to agree with the historical top choices. The 14 tree fits are counted separately from the neural networks.

## Reading the tables

- **Old** uses the frozen two-seed network from the previous study. **Corrected** runs that same network on clean clips after leveling. **Trained** uses the newly trained network. **Mix** averages old and new word distributions or recognition similarities on aligned inputs. A test clip has one observed view. Clean and stressed labels describe local validation conditions only.
- **Broken** subjects a held-out query to simulated camera change and noise. **Fixed** applies alignment before the old network. **Robust** runs the retrained network on that aligned query. **Mixed stress** averages the two networks. Training references remain unchanged at inference. We never send artificially perturbed test queries to the exported models.
- **Frozen** combines the two older neural components alone. **Ensemble** adds three previous recognition architectures, a dilated TCN, regional network and ordered tuple model. Their individual inputs and embeddings were recomputed. **Density** further restores the shape and temporal classifiers with their original weights. **Complete** includes the BiLSTM where matching checkpoints exist. Historical five-fold comparisons exclude the BiLSTM everywhere. Matching full comparisons exist for folds 0–1, former semifinal replay and test.
- **Geometry** keeps the earlier full density recipe and changes only the query coordinates and dependent features. **Fusion** also averages the newly trained models into the two main neural components. **Aligned**, **retrained**, **mixed** and **ensemble** are comparison files that omit some historical components. All outputs are locally validated.
- The independent factor check fixes the word count using the earlier ridge duration estimate, removes seed averaging and uses fresh transforms on folds 2–4 and replay. It tests viewpoint changes alone, additive noise alone, an increased noise level of 0.012 with a viewpoint change, and a separate shift with both hands masked for about 14% of the clip. The latter also includes the ordinary 0.008 noise.
- The six translation signers are partitioned into five groups. A strict model removes the held-out person from both sentences and the auxiliary isolated-sign dictionary. Recognition separately tests four signer exclusions with sufficient supported classes and five class exclusions that restore one reference of each excluded class only after fitting. These are harder protocols with different galleries.
- The supplied [scorer](../../data/final-public/metric.py) averages the two tasks equally. Translation is 40% BLEU-4, 30% ROUGE-L and 30% chrF++. Recognition is 40% accuracy and 60% macro F1. We compute each corpus score before averaging folds. Paired intervals use 2,000 within-fold resamples of the same clips on each side. They do not include uncertainty from selecting a method, repeated signers, retraining or the distribution of real camera shifts.

## Reproduction

Run `bash scripts/run_pose_study.sh` from the ML environment in the repository. It creates a new timestamped folder and runs sequentially. This study ran independent jobs concurrently where memory allowed. The runner assumes the earlier study caches, recognition checkpoints, both competition datasets and the local scorer already exist. It does not download or submit data. The earlier [density submission](../deep_study/submission_density.csv) is preserved.

[Source snapshot](source/) · [Run ledger](events.jsonl) · [Checkpoint and file audit](audit.json) · [Paired results](paired.json) · [Training and evaluation tests](tests.log)

## Export chosen after evaluation

The first choice, [core](submission_pose_core.csv), uses the aligned translation blend and the recognition mixture labeled core_fusion. It omits the BiLSTM so every component has validation coverage on all five folds. The corresponding simulated comparison is density_fused. The file called fusion adds the BiLSTM to this recipe. The choice between these files was made after reviewing the results. All seven files are retained to support comparisons.
