# Direct training on trimmed motion

[Protocol](protocol.md) · [Scores](comparison.md) · [Run ledger](events.jsonl) · [Checkpoint checks](audit.json) · [Source snapshot](source/)

## What changed

We compared three ways to prepare the neural networks. The prior Crop Sync and Crop DTW files provide the controls. The earlier run cropped queries at inference while training on clips with only the visibility crop. **Trim** also applies the motion crop to the real training clips, the isolated signs used to synthesize sentences, the extra simulated training view in recognition and the recognition reference gallery. **Warp** adds a DTW objective to Trim. This design separates the training loss from the input change. The Trim comparison against the earlier system includes the reference gallery change.

The crop removes quiet edges of at least six frames, with three frames of context and a cap of 20% per end. We reused the prior clip-specific camera correction, pose normalization, missing-hand handling and two sampling grids. No interior hold was removed. The earlier [motion analysis](../hold_study/RESULTS.md) explains the detector and its limits. Duration estimates, dictionaries and language priors stay matched to the control.

## How training uses DTW

The extra objective operates on hidden states. We average each sequence into six ordered intervals, normalize the vectors and compute all pairwise cosine distances. Alignment can move forward in either sequence or in both. A diagonal step counts twice, and the path stays within one interval of the diagonal. We enumerate all 571 valid paths, select the cheapest for each pair and backpropagate through that path. This is hard DTW with a gradient through the selected costs. The tests compare the result to an independent dynamic-programming calculation.

Every fourth update adds 0.4 times a symmetric contrastive loss on the resulting distances, at temperature 0.08. Translation compares two independently distorted views of each real sentence in the minibatch. Repeated draws of the same training clip share credit. No word timestamps are assumed. Recognition compares paired views of 96 distinct sign classes, using separate examples of the same sign when available. Both tasks retain their original losses and independent encoders.

## How prediction uses DTW

Training and inference vary independently. At inference we kept the earlier 16-interval frame matcher with a four-interval band. Sync mixes 40% of the frozen recognition Core, 40% of the cropped recognizer and 20% fixed-time frame comparisons. Hybrid substitutes DTW for that last 20%. DTW uses only the frame matcher for recognition. The three variants use identical translations for each training method, weighting the earlier word probabilities 25% and the cropped network probabilities 75% before length search. Solo evaluates each cropped network by itself with the usual decoding and density adjustment. The reference control must reproduce the original output on every recorded split and the prior three CSVs.

## Checks and interpretation

We used seeds 943 and 287 on the five existing folds, former semifinal replay and all-data fits. The schedules have 1,350 updates per translation fit and 1,500 per recognition fit. The same camera perturbations apply to held-out queries only at evaluation. Only natural test inputs go into exports. The participant and class exclusions use seed 943. The participant test drops the held-out signer from both translation data sources. Recognition retains queries with a supported label. Class exclusion adds a single reference per excluded class only after fitting. These extra checks use the available neural components in place of the full recognition Core.

The leaderboard metric weights both tracks equally. All folds are weighted equally, and replay is reported separately. The validation sets overlap earlier studies. Paired intervals sample the same clips on both sides within folds 2,000 times. They omit retraining, selection and signer variability. The camera test measures a specific simulated shift. It cannot predict a hidden score.

The runner in [source](source/run_warp_study.sh) resumes the named output directory from the repository root using the existing local data and prior study caches. This run trained both tracks concurrently. The runner uses sequential stages so a single command can reproduce the dependency order. Never mix edited recipes into an existing experiment directory.
