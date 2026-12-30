# The two rescue passes, by Harsh Markam

A pipeline that filters early has a weakness: a true match lost at the start can't come back. If blocking never proposes a pair, or the pruner drops it, no later model gets to see it.

Harsh built two passes that go looking for those lost pairs. They added 16,205 matched pairs to the final file.

| pass | what it brings back | matched pairs added | held-out validation gain | public score when added |
|---|---|---|---|---|
| **Pruner recovery** | true pairs that blocking found and the pruner threw away | 1,745 | +0.00031 and +0.00033 | about +0.00028 |
| **Blocking-miss recovery** | true pairs that blocking never found | 14,460 | +0.00079 and +0.00081 | +0.000669 |

The two validation numbers are the two halves of the held-out fold: thresholds tuned on one half, scored on the other, then swapped. The 1,745 are the recovered pairs that our wider candidate set didn't already contain.

## Pruner recovery

Code in `pruner_recovery/`: `build_extras.py`, `build_test.py`, `rec_cut.py`, `combine_final.py`.

On the validation fold, 24,705 true pairs were missing from the pruned set. Blocking had found 12,501 of them.

1. Take the pairs the pruner dropped that still had a pruner score of at least 0.003.
2. Score them with a small LightGBM that only sees text features. Pairs at 0.2 or more become candidates.
3. Score those with the MiniLM cross-encoder.
4. A recovery LightGBM (5 bags × 2 cross-encoder models, trained on folds 1–4) gives the final score.
5. Apply the same decision as everywhere else: two thresholds, then one owner per record.

A paired bootstrap put the gain between +0.00029 and +0.00044 (95% interval). With the recovery scores shuffled, the same steps lose 0.00069, so the gain does come from the model.

## Blocking-miss recovery

Code in `blocking_miss/`: `bmiss_BM_A/rb_*.py` (reverse search), `bmiss_BM_B/fz_*.py` (fuzzy names), `bmiss_BM_B/hk_*.py` (house numbers), `p2_reverse/` (the reverse index) and `bmiss_BM_B/fz_build.py` (final build).

The other 12,204 missing pairs were never proposed at all. About 60% of them had an empty address on the messy side. Three narrow searches go after them:

| search | how it looks | validation gain |
|---|---|---|
| reverse | starts from the messy record and finds its nearest businesses by name and address | +0.00065 |
| fuzzy name | only for records with no address: 200 nearest names, re-ranked by fuzzy matching, top 3 kept | +0.00012 |
| house number | India only: rare number strings such as `28/B/4/5/A/B` that few businesses share | +0.00003 |

Each search has its own LightGBM scorer trained on folds 1–4. Only pairs scoring 0.8 or more become candidates, which is why the pass added 14,579 candidates for 14,460 matches. On validation it added 3,607 pairs and 3,512 of them were right (97.4%).

Around noon that Sunday the rest of us had a go at the same problem by searching wider on names. It got back 8.8% of the lost pairs for about one extra candidate per business, so we dropped it after 17 minutes. Searching from the record's side and then filtering hard is what made the difference.

## Pairs that were scored but not listed

The organisers asked for the exact list of pairs the models look at. Two gaps between "scored" and "listed" were disclosed in the submission:

- In the original run, the pruner-recovery model scored 124,423 pairs and the cut to 19,931 came afterwards. The other scores were never used. The code here makes the cut first (`RN_THR = 0.2` in `build_test.py`), with the same decisions.
- The reverse search scored 190,721 pre-filtered pairs with a model that has a MiniLM feature, and listed the ones at 0.8 or more. That pool's pair list wasn't kept.

## Why it doesn't run from here

- It reads tables built on Harsh's machine: pruner scores for every blocked pair, earlier model scores, and the output of the reverse index.
- Two modules it imports, `p2.blocking` and `p2.features`, were never handed over. `p2_reverse/` is the rest of that package.
- It needs our fine-tuned MiniLM models (about 470 MB each).

The submission included the output files of both passes instead, and the final build adds only the pairs they contribute (`src/stack_recovery_band.py`, `src/stack_bm.py`).

## What was edited in this folder

- Before submission, machine paths became environment variables with relative defaults: `TEAMMATE_ROOT`, `TEAMMATE_P2`, `TM_FILE24`. Analysis-only scripts were left out.
- For this repository, the trained models, the logs and Harsh's two hand-off notes were left out. The methods and results above come from those notes.
