# Does a dedicated translation encoder help?

18 December 2026 · AIDA finals · Track 1

**Use [submission_shared_rank.csv](submission_shared_rank.csv) for the next comparison with [Agreement](../translation_lab/submission_agreement.csv).** It tests the proposed vocabulary filter with an independently trained encoder. The new model did better on four of five random folds and on the former semifinal test. Agreement still did better on held-out translation signers. Keep both files. No upload was made, and these local scores do not demonstrate a leaderboard improvement.

| Track 1 model, seed 42 | Five-fold mean | Former semifinal test | Held-out signers, pooled |
|---|---:|---:|---:|
| Previous Agreement | 0.15605 | 0.13066 | **0.04898** |
| Motion retrieval alone | 0.15683 | 0.13207 | 0.04173 |
| Full sign bank, reranking | 0.16066 | 0.13386 | 0.04283 |
| **Shared words only, reranking** | **0.16184** | **0.13448** | 0.04326 |
| Shared words plus speed variation, direct generation | 0.11020 | 0.11117 | 0.04373 |

The suggested CSV changes 38 of 50 translations. It contains 39 distinct sentences and repeats the most frequent one four times, compared with 35 and eleven for Agreement. Diversity alone does not establish quality. All 124 Track 2 answers are identical to Agreement. All nine exports passed row count, order, alignment, nonempty text, recognition vocabulary and CSV round-trip checks.

The five-fold difference from Agreement was +0.00579. A paired 95% bootstrap interval ran from −0.00163 to +0.01289. The gap could reflect sampling variation. A different earlier [neural ranker](../translation_lab/RESULTS.md) reached 0.16242 on random folds but only 0.12938 on replay. This study did not set a new record on every measure.

## Where the vocabulary filter helps

The complete Track 1 set has 281 sentences with 697 distinct words. Of 1,498 Track 2 labels, 182 match a Track 1 word exactly. Filtering leaves **201 of 1,737 isolated clips**. Including contiguous phrases up to four words adds only one clip. We recomputed the filter inside each training fold, where it retained 168–183 clips.

The reverse operation would delete **784 of 1,265 word occurrences**, leave 37 sentences empty and preserve only 12 complete sentences. We kept every main target intact and tested deletion in an auxiliary alignment loss. Restricting that loss to shared words lost on all five folds, averaging 0.08079 versus 0.09170 for full alignment. The same setup without alignment scored 0.10935. Exact spelling is a weak substitute for a signed-word alignment.

| Three-seed comparison | Direct mean | Direct replay | Reranked mean | Reranked replay |
|---|---:|---:|---:|---:|
| Full sign bank | 0.10228 | 0.07901 | 0.15816 | 0.13082 |
| Filtered sign bank | 0.09863 | 0.08845 | **0.16058** | **0.13335** |
| Full bank plus speed variation | 0.10175 | 0.07828 | 0.15747 | 0.13024 |
| Filtered bank plus speed variation | **0.10557** | **0.09449** | 0.15929 | 0.13273 |

These are averages over seeds 42, 137 and 2026. Each mean uses five folds per seed. The CSV uses seed 42. Holding the shortlist fixed, filtered pretraining improved reranking by 0.00242 over the full bank, winning 10 of 15 comparisons. The paired interval was +0.00037 to +0.00450. Direct generation fell by 0.00365 on average with filtering alone. A matched-size bank of unrelated signs also performed similarly to the filtered bank for direct generation at seed 42.

## What the augmentation tests showed

- **Speed variation** improved the filtered direct model by 0.00693 across three seeds, winning 9 of 15 comparisons. The interval of −0.00015 to +0.01413 includes zero. On the full bank the average change was −0.00053. For filtered reranking it was −0.00129. Leave speed variation off for the suggested ranker.
- **Brief hand occlusion** gained 0.00774 against the filtered direct baseline over two seeds, winning 7 of 10 comparisons. Time and finger masking gained 0.00349 on average, with substantially different results by seed. Both intervals included zero.
- **Joining clips and sentences** gained 0.00519 over the plain filtered baseline across two seeds, but the recipe also includes speed variation and masking. Against the same augmentation without joining, it lost 0.00489 at seed 42. Oversampling shared signs in the full bank lost 0.00225 at that seed.

## Is the decoder reading a sequence?

The filtered speed model scored 0.11020 in order, 0.08651 with frames reversed, 0.08933 with frames shuffled and 0.02751 with a different clip. This shows sensitivity to both clip content and ordering. The residual score after shuffling suggests static shapes or overall motion statistics also matter. See the [order checks](order.json).

The [direct generator](submission_speed.csv) produced 91 sentences absent from its respective training libraries across the 281 held-out clips. It matched two full references exactly. The selected ranker matched four, the only four available verbatim in its libraries. Ranking wins on partial word and character overlap, yet it cannot compose a new sentence. On replay, both methods scored zero on corpus BLEU-4. All replay credit came from ROUGE-L and chrF++.

**Vocabulary is the largest measured constraint on exact generation.** In random folds, 246 of 281 references had at least one unseen word. Of 555 unseen word occurrences, 132 had an exact label in the isolated bank. Even a perfect dictionary lookup would raise the number of fully covered references from 35 to just 60. In the signer check 847 word occurrences were unseen. This helps explain why that split is so difficult, alongside its smaller training sets. A useful next experiment is a decoder that can copy isolated labels excluded by the training vocabulary and compose remaining words from subword units. Measure it separately on references with unseen words.

## Evidence and scope

[Research and methods](methods.md) · [All folds and paired comparisons](comparison.md) · [Vocabulary counts](coverage.json) · [Generation diagnostics](diagnostics.json) · [Audit and file hashes](audit.json) · [Event log](events.jsonl) · [Full test suite](suite.log)

The study verified 216 distinct translation checkpoints and 63 isolated-sign pretraining checkpoints. It used 17 training recipes, with extra seeds and signer checks for selected comparisons. The full suite passed 40 tests with 24 warnings. A preliminary CPU run was stopped and its one completed fit archived separately. All final speed comparisons used GPU fits. The first export check encountered a missing import, which was fixed before rerunning the complete audit. An interim hash check overlapped active training, so the final verification rechecked all files after training finished.
